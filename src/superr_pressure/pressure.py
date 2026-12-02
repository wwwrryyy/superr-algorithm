"""Hybrid Pressure Index: Match-grouped CV Win Probability, Leverage, Crisis, and Regime Split."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .config import PipelineConfig


class MonotonicityViolationError(RuntimeError):
    """Raised when fitted Win-Probability models fail the monotonicity grid audit."""


OUTCOME_SPECS: Tuple[Tuple[str, int, int, int], ...] = (
    # (name, runs_delta, wkt_delta, legal_ball_delta)
    ("wicket", 0, 1, 1),
    ("0", 0, 0, 1),
    ("1", 1, 0, 1),
    ("2", 2, 0, 1),
    ("4", 4, 0, 1),
    ("6", 6, 0, 1),
    ("wide", 1, 0, 0),
)


@dataclass
class ParExpectations:
    """Fold-safe empirical par scoring rate and progress curves."""

    par_rpo_global: float
    par_rpo_by_ctx: Dict[Tuple[str, str, int], float]
    par_rpo_by_tier_season: Dict[Tuple[str, str], float]
    progress_grid: np.ndarray
    cum_run_share: np.ndarray
    cum_wkts_curve: np.ndarray

    def lookup_par_rpo(
        self, comp_tier: pd.Series, season_band: pd.Series, venue_id: pd.Series
    ) -> np.ndarray:
        out = np.full(len(comp_tier), self.par_rpo_global, dtype=float)
        for i, (t, s, v) in enumerate(zip(comp_tier, season_band, venue_id)):
            v_int = int(v) if pd.notna(v) else -1
            if (t, s, v_int) in self.par_rpo_by_ctx:
                out[i] = self.par_rpo_by_ctx[(t, s, v_int)]
            elif (t, s) in self.par_rpo_by_tier_season:
                out[i] = self.par_rpo_by_tier_season[(t, s)]
        return out

    def expected_score(
        self, par_rpo: np.ndarray, allotted_balls: np.ndarray, progress: np.ndarray
    ) -> np.ndarray:
        share = np.interp(np.clip(progress, 0.0, 1.0), self.progress_grid, self.cum_run_share)
        par_total = par_rpo * (allotted_balls / 6.0)
        return par_total * share

    def expected_wickets(self, progress: np.ndarray) -> np.ndarray:
        return np.interp(np.clip(progress, 0.0, 1.0), self.progress_grid, self.cum_wkts_curve)


@dataclass
class WinProbModelBundle:
    """Collection of fold-trained Logistic Regression WP models and par norms."""

    inn1_models: List[Tuple[StandardScaler, LogisticRegression]]
    inn2_models: List[Tuple[StandardScaler, LogisticRegression]]
    par_rpo_global: float
    par_by_fold: List[ParExpectations] | None = None


@dataclass
class PressureResult:
    """Outputs of the Hybrid Pressure Engine."""

    deliveries: pd.DataFrame
    model_bundle: WinProbModelBundle
    fold_ids: np.ndarray

    def evaluate_state_leverage(
        self,
        innings: int,
        balls_remaining: int,
        allotted_balls: int,
        wickets_lost_before: int,
        runs_needed: float,
        score_vs_par: float,
        par_rpo: float,
        phase: str,
    ) -> float:
        """Compute expected |ΔWP| at an arbitrary single match state using ensemble mean."""
        probs = _default_phase_probs(phase)
        row = {
            "innings": innings,
            "balls_remaining": balls_remaining,
            "allotted_balls": allotted_balls,
            "frac_remaining": balls_remaining / max(allotted_balls, 1),
            "wickets_lost_before": wickets_lost_before,
            "wickets_in_hand": 10 - wickets_lost_before,
            "runs_needed": runs_needed,
            "team_score_before": max(0.0, score_vs_par + par_rpo * ((allotted_balls - balls_remaining) / 6.0)),
            "par_rpo": par_rpo,
            "score_vs_par": score_vs_par,
        }
        return float(
            _compute_counterfactual_leverage_single(
                row,
                self.model_bundle.inn1_models if innings == 1 else self.model_bundle.inn2_models,
                self.model_bundle.par_by_fold[-1] if self.model_bundle.par_by_fold else None,
                probs,
                rrr_cap=36.0,
            )
        )


def _default_phase_probs(phase: str) -> Dict[str, float]:
    if phase == "PP":
        return {"wicket": 0.04, "0": 0.42, "1": 0.30, "2": 0.06, "4": 0.12, "6": 0.03, "wide": 0.03}
    if phase == "DEATH":
        return {"wicket": 0.07, "0": 0.27, "1": 0.32, "2": 0.08, "4": 0.13, "6": 0.09, "wide": 0.04}
    return {"wicket": 0.045, "0": 0.33, "1": 0.40, "2": 0.07, "4": 0.085, "6": 0.04, "wide": 0.03}


def _fit_par_expectations(train_df: pd.DataFrame, shrink_m: float = 10.0) -> ParExpectations:
    """Compute fold-safe expected scoring rates and innings-1 progress curves."""
    inn1_matches = (
        train_df.loc[train_df["innings"] == 1]
        .drop_duplicates("match_id")
        .copy()
    )
    if inn1_matches.empty:
        inn1_matches = train_df.drop_duplicates("match_id").copy()

    inn1_matches["match_rpo"] = 6.0 * inn1_matches["innings_final_score"] / np.maximum(
        inn1_matches["allotted_balls"], 1
    )
    global_rpo = float(inn1_matches["match_rpo"].mean())

    tier_season_means: Dict[Tuple[str, str], float] = {}
    for (t, s), g in inn1_matches.groupby(["comp_tier", "season_band"]):
        tier_season_means[(str(t), str(s))] = float(
            (g["match_rpo"].sum() + 3.0 * global_rpo) / (len(g) + 3.0)
        )

    ctx_means: Dict[Tuple[str, str, int], float] = {}
    for (t, s, v), g in inn1_matches.groupby(["comp_tier", "season_band", "venue_id"]):
        parent = tier_season_means.get((str(t), str(s)), global_rpo)
        v_int = int(v) if pd.notna(v) else -1
        ctx_means[(str(t), str(s), v_int)] = float(
            (g["match_rpo"].sum() + shrink_m * parent) / (len(g) + shrink_m)
        )

    # Progress curve from innings-1 deliveries
    inn1_balls = train_df.loc[train_df["innings"] == 1].copy()
    grid = np.linspace(0.0, 1.0, 21)
    if inn1_balls.empty:
        return ParExpectations(
            par_rpo_global=global_rpo,
            par_rpo_by_ctx=ctx_means,
            par_rpo_by_tier_season=tier_season_means,
            progress_grid=grid,
            cum_run_share=grid.copy(),
            cum_wkts_curve=6.0 * grid,
        )

    inn1_balls["progress"] = 1.0 - inn1_balls["frac_remaining"]
    inn1_balls["run_share"] = inn1_balls["team_score_before"] / np.maximum(
        inn1_balls["innings_final_score"], 1
    )
    inn1_balls["p_bin"] = np.round(inn1_balls["progress"] * 20.0).astype(int).clip(0, 20)
    binned = inn1_balls.groupby("p_bin").agg(
        share=("run_share", "mean"),
        wkts=("wickets_lost_before", "mean"),
    )
    share_vals = np.interp(np.arange(21), binned.index.to_numpy(), binned["share"].to_numpy())
    share_vals[0] = 0.0
    share_vals[-1] = 1.0
    share_vals = np.maximum.accumulate(np.clip(share_vals, 0.0, 1.0))

    wkt_vals = np.interp(np.arange(21), binned.index.to_numpy(), binned["wkts"].to_numpy())
    wkt_vals[0] = 0.0
    wkt_vals = np.maximum.accumulate(np.clip(wkt_vals, 0.0, 9.0))

    return ParExpectations(
        par_rpo_global=global_rpo,
        par_rpo_by_ctx=ctx_means,
        par_rpo_by_tier_season=tier_season_means,
        progress_grid=grid,
        cum_run_share=share_vals,
        cum_wkts_curve=wkt_vals,
    )


def _build_inn1_X(
    score_vs_par: np.ndarray, wickets_lost: np.ndarray, frac_rem: np.ndarray
) -> np.ndarray:
    return np.column_stack(
        [
            score_vs_par,
            wickets_lost,
            frac_rem,
            wickets_lost * frac_rem,
        ]
    )


def _build_inn2_X(
    runs_needed: np.ndarray,
    balls_rem: np.ndarray,
    allotted_balls: np.ndarray,
    wickets_lost: np.ndarray,
    par_rpo: np.ndarray,
    rrr_cap: float,
) -> np.ndarray:
    safe_balls = np.maximum(balls_rem, 1.0)
    safe_runs = np.maximum(runs_needed, 1.0)
    frac_rem = safe_balls / np.maximum(allotted_balls, 1.0)
    wkts_in_hand = 10.0 - np.clip(wickets_lost, 0.0, 9.0)
    rrr = np.minimum(6.0 * safe_runs / safe_balls, rrr_cap)
    return np.column_stack(
        [
            np.log1p(safe_runs),
            frac_rem,
            wkts_in_hand,
            rrr,
            rrr - par_rpo,
        ]
    )


def _predict_models(
    models: List[Tuple[StandardScaler, LogisticRegression]], X: np.ndarray
) -> np.ndarray:
    preds = np.zeros(len(X), dtype=float)
    for scaler, lr in models:
        Xs = scaler.transform(X)
        preds += lr.predict_proba(Xs)[:, 1]
    return preds / len(models)


def check_wp_monotonicity(bundle: WinProbModelBundle, rrr_cap: float = 36.0) -> None:
    """Audit fitted WP models across realistic grids; abort if monotonicity breaks."""
    tol = 1e-4

    # Innings 2: WP must be non-increasing in runs_needed and wickets_lost
    runs_grid = np.array([5.0, 15.0, 30.0, 60.0, 100.0, 140.0])
    for balls_rem in (6, 24, 60, 96):
        for w in (1, 4, 7):
            X2 = _build_inn2_X(
                runs_needed=runs_grid,
                balls_rem=np.full_like(runs_grid, float(balls_rem)),
                allotted_balls=np.full_like(runs_grid, 120.0),
                wickets_lost=np.full_like(runs_grid, float(w)),
                par_rpo=np.full_like(runs_grid, bundle.par_rpo_global),
                rrr_cap=rrr_cap,
            )
            wp_runs = _predict_models(bundle.inn2_models, X2)
            if np.any(np.diff(wp_runs) > tol):
                raise MonotonicityViolationError(
                    f"Inn2 WP failed monotonicity wrt runs_needed at balls={balls_rem}, w={w}: {wp_runs}"
                )

    w_grid = np.arange(0, 10, dtype=float)
    for balls_rem in (12, 36, 72):
        for r_need in (20.0, 60.0, 110.0):
            X2w = _build_inn2_X(
                runs_needed=np.full_like(w_grid, r_need),
                balls_rem=np.full_like(w_grid, float(balls_rem)),
                allotted_balls=np.full_like(w_grid, 120.0),
                wickets_lost=w_grid,
                par_rpo=np.full_like(w_grid, bundle.par_rpo_global),
                rrr_cap=rrr_cap,
            )
            wp_wkts = _predict_models(bundle.inn2_models, X2w)
            if np.any(np.diff(wp_wkts) > tol):
                raise MonotonicityViolationError(
                    f"Inn2 WP failed monotonicity wrt wickets_lost at balls={balls_rem}, runs={r_need}: {wp_wkts}"
                )

    # Innings 1: WP must be non-decreasing in score_vs_par and non-increasing in wickets_lost
    svp_grid = np.array([-40.0, -20.0, 0.0, 20.0, 40.0])
    for frac in (0.25, 0.50, 0.75):
        X1s = _build_inn1_X(
            score_vs_par=svp_grid,
            wickets_lost=np.full_like(svp_grid, 2.0),
            frac_rem=np.full_like(svp_grid, frac),
        )
        wp1_s = _predict_models(bundle.inn1_models, X1s)
        if np.any(np.diff(wp1_s) < -tol):
            raise MonotonicityViolationError(
                f"Inn1 WP failed monotonicity wrt score_vs_par at frac={frac}: {wp1_s}"
            )

        X1w = _build_inn1_X(
            score_vs_par=np.zeros_like(w_grid),
            wickets_lost=w_grid,
            frac_rem=np.full_like(w_grid, frac),
        )
        wp1_w = _predict_models(bundle.inn1_models, X1w)
        if np.any(np.diff(wp1_w) > tol):
            raise MonotonicityViolationError(
                f"Inn1 WP failed monotonicity wrt wickets_lost at frac={frac}: {wp1_w}"
            )


def _compute_empirical_phase_probs(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Estimate empirical outcome distribution {wicket, 0, 1, 2, 4, 6, wide} per phase."""
    out: Dict[str, Dict[str, float]] = {}
    for phase in ("PP", "MID", "DEATH"):
        sub = df.loc[df["phase"] == phase]
        if len(sub) < 50:
            out[phase] = _default_phase_probs(phase)
            continue
        is_wide = sub["extras_clean"] == "wide"
        is_wkt = sub["is_valid_wicket"] & ~is_wide
        r = sub["team_runs_ball"]
        counts = {
            "wicket": float(is_wkt.sum()),
            "wide": float(is_wide.sum()),
            "0": float((~is_wide & ~is_wkt & (r == 0)).sum()),
            "1": float((~is_wide & ~is_wkt & (r == 1)).sum()),
            "2": float((~is_wide & ~is_wkt & (r == 2)).sum()),
            "4": float((~is_wide & ~is_wkt & (r == 4)).sum()),
            "6": float((~is_wide & ~is_wkt & (r == 6)).sum()),
        }
        tot = sum(counts.values())
        if tot <= 0:
            out[phase] = _default_phase_probs(phase)
        else:
            out[phase] = {k: v / tot for k, v in counts.items()}
    return out


def _compute_counterfactual_leverage_single(
    row: dict,
    models: List[Tuple[StandardScaler, LogisticRegression]],
    par: ParExpectations | None,
    phase_probs: Dict[str, float],
    rrr_cap: float,
) -> float:
    inn = int(row["innings"])
    balls_rem = float(row["balls_remaining"])
    allotted = float(row["allotted_balls"])
    wkts = float(row["wickets_lost_before"])
    par_rpo = float(row["par_rpo"])

    if inn == 1:
        X_cur = _build_inn1_X(
            np.array([row["score_vs_par"]]),
            np.array([wkts]),
            np.array([balls_rem / allotted]),
        )
        wp_cur = float(_predict_models(models, X_cur)[0])
    else:
        X_cur = _build_inn2_X(
            np.array([row["runs_needed"]]),
            np.array([balls_rem]),
            np.array([allotted]),
            np.array([wkts]),
            np.array([par_rpo]),
            rrr_cap,
        )
        wp_cur = float(_predict_models(models, X_cur)[0])

    lev = 0.0
    for name, r_d, w_d, b_d in OUTCOME_SPECS:
        p_o = phase_probs[name]
        if p_o <= 0:
            continue
        next_balls = max(balls_rem - b_d, 0.0)
        next_wkts = wkts + w_d
        if inn == 1:
            all_out_or_end = (next_wkts >= 10) or (next_balls <= 0)
            next_frac = 0.0 if all_out_or_end else (next_balls / allotted)
            next_progress = 1.0 - next_frac
            if par is not None:
                exp_next = float(
                    par.expected_score(
                        np.array([par_rpo]), np.array([allotted]), np.array([next_progress])
                    )[0]
                )
            else:
                exp_next = par_rpo * (allotted / 6.0) * next_progress
            next_svp = (row["team_score_before"] + r_d) - exp_next
            X_next = _build_inn1_X(
                np.array([next_svp]),
                np.array([min(next_wkts, 9.0)]),
                np.array([next_frac]),
            )
            wp_next = float(_predict_models(models, X_next)[0])
        else:
            next_need = row["runs_needed"] - r_d
            if next_need <= 0:
                wp_next = 1.0
            elif next_balls <= 0 or next_wkts >= 10:
                wp_next = 0.0
            else:
                X_next = _build_inn2_X(
                    np.array([next_need]),
                    np.array([next_balls]),
                    np.array([allotted]),
                    np.array([next_wkts]),
                    np.array([par_rpo]),
                    rrr_cap,
                )
                wp_next = float(_predict_models(models, X_next)[0])
        lev += p_o * abs(wp_next - wp_cur)
    return lev


def _vectorized_leverage_for_subset(
    sub: pd.DataFrame,
    models: List[Tuple[StandardScaler, LogisticRegression]],
    par: ParExpectations,
    phase_probs: Dict[str, Dict[str, float]],
    rrr_cap: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute WP and expected counterfactual |ΔWP| in vectorized form for a subset."""
    n = len(sub)
    if n == 0:
        return np.array([]), np.array([])

    inn = int(sub["innings"].iloc[0])
    balls_rem = sub["balls_remaining"].to_numpy(dtype=float)
    allotted = sub["allotted_balls"].to_numpy(dtype=float)
    wkts = sub["wickets_lost_before"].to_numpy(dtype=float)
    par_rpo = sub["par_rpo"].to_numpy(dtype=float)
    phases = sub["phase"].to_numpy()

    if inn == 1:
        team_score = sub["team_score_before"].to_numpy(dtype=float)
        svp = sub["score_vs_par"].to_numpy(dtype=float)
        X_cur = _build_inn1_X(svp, wkts, balls_rem / allotted)
        wp_cur = _predict_models(models, X_cur)
    else:
        runs_need = sub["runs_needed"].to_numpy(dtype=float)
        X_cur = _build_inn2_X(runs_need, balls_rem, allotted, wkts, par_rpo, rrr_cap)
        wp_cur = _predict_models(models, X_cur)

    lev = np.zeros(n, dtype=float)
    for name, r_d, w_d, b_d in OUTCOME_SPECS:
        p_o = np.array([phase_probs[ph][name] for ph in phases], dtype=float)
        next_balls = np.maximum(balls_rem - b_d, 0.0)
        next_wkts = wkts + w_d
        if inn == 1:
            ended = (next_wkts >= 10.0) | (next_balls <= 0.0)
            next_frac = np.where(ended, 0.0, next_balls / allotted)
            next_progress = 1.0 - next_frac
            exp_next = par.expected_score(par_rpo, allotted, next_progress)
            next_svp = (team_score + r_d) - exp_next
            X_next = _build_inn1_X(next_svp, np.minimum(next_wkts, 9.0), next_frac)
            wp_next = _predict_models(models, X_next)
        else:
            next_need = runs_need - r_d
            won = next_need <= 0.0
            lost = (~won) & ((next_balls <= 0.0) | (next_wkts >= 10.0))
            active = (~won) & (~lost)
            wp_next = np.zeros(n, dtype=float)
            wp_next[won] = 1.0
            if np.any(active):
                X_next = _build_inn2_X(
                    next_need[active],
                    next_balls[active],
                    allotted[active],
                    next_wkts[active],
                    par_rpo[active],
                    rrr_cap,
                )
                wp_next[active] = _predict_models(models, X_next)

        lev += p_o * np.abs(wp_next - wp_cur)

    return wp_cur, lev


def _pct_rank(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr
    return rankdata(arr, method="average") / float(len(arr))


def compute_pressure_index(df_state: pd.DataFrame, cfg: PipelineConfig) -> PressureResult:
    """Fit grouped-CV Win-Probability models, run monotonicity audit, and assign Pressure Index."""
    df = df_state.copy()
    decisive_mask = (df["match_status"] == "decisive") & df["batting_team_won"].notna()
    decisive_matches = df.loc[decisive_mask, "match_id"].unique()
    if len(decisive_matches) < 2:
        raise ValueError("Need at least 2 decisive matches to train grouped-CV WP models.")

    n_splits = min(cfg.wp_cv_folds, len(decisive_matches))
    gkf = GroupKFold(n_splits=n_splits)

    # Assign match-level fold IDs (-1 for non-decisive ties)
    dec_df = df.loc[decisive_mask].copy()
    fold_series = pd.Series(-1, index=df.index, dtype=int)
    for fold_idx, (_, val_pos) in enumerate(gkf.split(dec_df, dec_df["batting_team_won"], dec_df["match_id"])):
        fold_series.iloc[dec_df.index[val_pos]] = fold_idx

    # Assert zero match overlap across folds
    for f in range(n_splits):
        val_m = set(df.loc[fold_series == f, "match_id"].unique())
        tr_m = set(df.loc[(fold_series != f) & (fold_series >= 0), "match_id"].unique())
        assert val_m.isdisjoint(tr_m), "GroupKFold leaked match_id across train/val folds!"

    inn1_models: List[Tuple[StandardScaler, LogisticRegression]] = []
    inn2_models: List[Tuple[StandardScaler, LogisticRegression]] = []
    par_by_fold: List[ParExpectations] = []

    wp_pred = np.full(len(df), np.nan, dtype=float)
    par_rpo_col = np.full(len(df), np.nan, dtype=float)
    score_vs_par_col = np.full(len(df), np.nan, dtype=float)
    exp_wkts_col = np.full(len(df), np.nan, dtype=float)

    for f in range(n_splits):
        tr_mask = (fold_series != f) & (fold_series >= 0)
        val_mask = fold_series == f
        par = _fit_par_expectations(df.loc[tr_mask])
        par_by_fold.append(par)

        # Compute fold-safe par expectations for train and val
        for mask in (tr_mask, val_mask):
            sub = df.loc[mask]
            rpo = par.lookup_par_rpo(sub["comp_tier"], sub["season_band"], sub["venue_id"])
            prog = 1.0 - sub["frac_remaining"].to_numpy(dtype=float)
            exp_s = par.expected_score(rpo, sub["allotted_balls"].to_numpy(dtype=float), prog)
            par_rpo_col[mask] = rpo
            score_vs_par_col[mask] = sub["team_score_before"].to_numpy(dtype=float) - exp_s
            exp_wkts_col[mask] = par.expected_wickets(prog)

        # Fit Innings 1 LR on training fold
        tr1 = tr_mask & (df["innings"] == 1)
        X1_tr = _build_inn1_X(
            score_vs_par_col[tr1],
            df.loc[tr1, "wickets_lost_before"].to_numpy(dtype=float),
            df.loc[tr1, "frac_remaining"].to_numpy(dtype=float),
        )
        y1_tr = df.loc[tr1, "batting_team_won"].to_numpy(dtype=int)
        sc1 = StandardScaler().fit(X1_tr)
        lr1 = LogisticRegression(C=cfg.wp_c_reg, max_iter=500, random_state=cfg.random_seed)
        lr1.fit(sc1.transform(X1_tr), y1_tr)
        inn1_models.append((sc1, lr1))

        # Fit Innings 2 LR on training fold
        tr2 = tr_mask & (df["innings"] == 2)
        X2_tr = _build_inn2_X(
            df.loc[tr2, "runs_needed"].to_numpy(dtype=float),
            df.loc[tr2, "balls_remaining"].to_numpy(dtype=float),
            df.loc[tr2, "allotted_balls"].to_numpy(dtype=float),
            df.loc[tr2, "wickets_lost_before"].to_numpy(dtype=float),
            par_rpo_col[tr2],
            cfg.rrr_cap,
        )
        y2_tr = df.loc[tr2, "batting_team_won"].to_numpy(dtype=int)
        sc2 = StandardScaler().fit(X2_tr)
        lr2 = LogisticRegression(C=cfg.wp_c_reg, max_iter=500, random_state=cfg.random_seed)
        lr2.fit(sc2.transform(X2_tr), y2_tr)
        inn2_models.append((sc2, lr2))

    # Full-data par expectations for unseen (tie) scoring & monotonicity global scale
    par_full = _fit_par_expectations(df.loc[decisive_mask])
    bundle = WinProbModelBundle(
        inn1_models=inn1_models,
        inn2_models=inn2_models,
        par_rpo_global=par_full.par_rpo_global,
        par_by_fold=par_by_fold,
    )
    check_wp_monotonicity(bundle, rrr_cap=cfg.rrr_cap)

    # Fill tie matches (fold == -1) with full par expectations
    tie_mask = fold_series == -1
    if tie_mask.any():
        sub_t = df.loc[tie_mask]
        rpo_t = par_full.lookup_par_rpo(sub_t["comp_tier"], sub_t["season_band"], sub_t["venue_id"])
        prog_t = 1.0 - sub_t["frac_remaining"].to_numpy(dtype=float)
        par_rpo_col[tie_mask] = rpo_t
        score_vs_par_col[tie_mask] = sub_t["team_score_before"].to_numpy(dtype=float) - par_full.expected_score(
            rpo_t, sub_t["allotted_balls"].to_numpy(dtype=float), prog_t
        )
        exp_wkts_col[tie_mask] = par_full.expected_wickets(prog_t)

    df["par_rpo"] = par_rpo_col
    df["score_vs_par"] = score_vs_par_col
    df["expected_wickets_at_ball"] = exp_wkts_col

    phase_probs = _compute_empirical_phase_probs(df)
    lev_col = np.zeros(len(df), dtype=float)

    # Score out-of-fold for decisive matches; 5-fold ensemble mean for ties
    for f in range(n_splits):
        for inn in (1, 2):
            mask = (fold_series == f) & (df["innings"] == inn)
            if not mask.any():
                continue
            models = [inn1_models[f]] if inn == 1 else [inn2_models[f]]
            wp_vals, lev_vals = _vectorized_leverage_for_subset(
                df.loc[mask], models, par_by_fold[f], phase_probs, cfg.rrr_cap
            )
            wp_pred[mask] = wp_vals
            lev_col[mask] = lev_vals

    if tie_mask.any():
        for inn in (1, 2):
            mask = tie_mask & (df["innings"] == inn)
            if not mask.any():
                continue
            models = inn1_models if inn == 1 else inn2_models
            wp_vals, lev_vals = _vectorized_leverage_for_subset(
                df.loc[mask], models, par_full, phase_probs, cfg.rrr_cap
            )
            wp_pred[mask] = wp_vals
            lev_col[mask] = lev_vals

    df["wp_pred"] = wp_pred
    df["leverage"] = lev_col

    # Innings-1 crisis parity: positive excess wickets or par deficit (0/0 in over 1 stays ~0)
    inn1_mask = df["innings"] == 1
    wkt_excess = np.maximum(
        df.loc[inn1_mask, "wickets_lost_before"] - df.loc[inn1_mask, "expected_wickets_at_ball"],
        0.0,
    )
    score_def = np.maximum(-df.loc[inn1_mask, "score_vs_par"], 0.0)
    z_wkt = wkt_excess / max(float(wkt_excess.std(ddof=0)), 1e-6)
    z_def = score_def / max(float(score_def.std(ddof=0)), 1e-6)
    df["crisis_inn1"] = 0.0
    # Weight early collapses heavily and avoid flagging 0/0 opening overs as high pressure
    df.loc[inn1_mask, "crisis_inn1"] = 1.25 * z_wkt + 0.75 * z_def

    # Blend & knockout bonus, then rank within innings for deliberate 25% parity
    raw_pressure = np.zeros(len(df), dtype=float)
    if inn1_mask.any():
        prog1 = 1.0 - df.loc[inn1_mask, "frac_remaining"].to_numpy(dtype=float)
        # Weight raw WP leverage toward middle/death overs so 0/0 over 1 doesn't dominate
        lev1_adj = df.loc[inn1_mask, "leverage"].to_numpy() * (0.30 + 0.70 * prog1)
        pct_l1 = _pct_rank(lev1_adj)
        pct_c1 = _pct_rank(df.loc[inn1_mask, "crisis_inn1"].to_numpy())
        raw_pressure[inn1_mask] = (
            cfg.inn1_leverage_weight * pct_l1 + cfg.inn1_crisis_weight * pct_c1
        )
    inn2_mask = df["innings"] == 2
    if inn2_mask.any():
        raw_pressure[inn2_mask] = _pct_rank(df.loc[inn2_mask, "leverage"].to_numpy())

    ko_mask = df["knock_out"].to_numpy(dtype=int) == 1
    raw_pressure = np.where(
        ko_mask, np.minimum(1.0, raw_pressure * cfg.knockout_multiplier), raw_pressure
    )
    df["raw_pressure"] = raw_pressure

    df["pressure_index"] = df.groupby("innings")["raw_pressure"].transform(
        lambda s: _pct_rank(s.to_numpy())
    )
    df["is_high_pressure"] = df["pressure_index"] >= cfg.high_pressure_quantile

    return PressureResult(deliveries=df, model_bundle=bundle, fold_ids=fold_series.to_numpy())
