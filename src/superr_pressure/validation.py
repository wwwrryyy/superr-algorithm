"""5-Check Validation Suite: WP calibration, regime divergence, split stability, bootstrap CIs, sensitivity."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, ttest_ind
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .config import PipelineConfig
from .pressure import _pct_rank
from .ranking import compute_composite_components, rank_players
from .valuation import extract_nonstriker_runout_events


def evaluate_wp_calibration(df: pd.DataFrame, cfg: PipelineConfig) -> Dict[str, object]:
    """Check 1: 5-fold grouped OOF Brier, log-loss, AUC, and 10-bin reliability per innings."""
    dec = df.loc[(df["match_status"] == "decisive") & df["batting_team_won"].notna()].copy()
    out: Dict[str, object] = {}

    for inn in (1, 2):
        sub = dec.loc[dec["innings"] == inn].copy()
        y = sub["batting_team_won"].to_numpy(dtype=int)
        p = np.clip(sub["wp_pred"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)

        brier = float(brier_score_loss(y, p))
        ll = float(log_loss(y, p, labels=[0, 1]))
        auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")

        sub["_bin"] = pd.qcut(p, q=min(10, len(np.unique(p))), duplicates="drop")
        bins_df = (
            sub.assign(_p=p, _y=y)
            .groupby("_bin", observed=True)
            .agg(mean_pred=("_p", "mean"), mean_actual=("_y", "mean"), n=("_y", "size"))
            .reset_index(drop=True)
        )
        max_gap = float((bins_df["mean_pred"] - bins_df["mean_actual"]).abs().max())
        max_allowed = cfg.max_brier_inn1 if inn == 1 else cfg.max_brier_inn2

        out[f"innings_{inn}"] = {
            "n_balls": int(len(sub)),
            "brier": brier,
            "brier_threshold": max_allowed,
            "brier_pass": bool(brier <= max_allowed),
            "log_loss": ll,
            "roc_auc": auc,
            "max_decile_gap": max_gap,
            "decile_gap_pass": bool(max_gap <= cfg.max_calib_decile_gap),
            "bins": bins_df.to_dict(orient="records"),
        }
    return out


def _two_prop_ztest(k1: int, n1: int, k2: int, n2: int) -> float:
    if n1 == 0 or n2 == 0:
        return 1.0
    p_pool = (k1 + k2) / (n1 + n2)
    se = np.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2), 1e-12))
    z = abs((k1 / n1) - (k2 / n2)) / se
    return float(2.0 * (1.0 - norm.cdf(z)))


def evaluate_regime_divergence(df: pd.DataFrame) -> Dict[str, object]:
    """Check 2: Compare Low/Normal vs High-Pressure run rate, dot%, boundary%, and wicket rate."""
    low = df.loc[~df["is_high_pressure"]]
    high = df.loc[df["is_high_pressure"]]

    # Run rate per legal over (6 * runs per legal ball, approximated over deliveries scaled to 6)
    low_legal = low.loc[low["is_legal_ball"], "team_runs_ball"].to_numpy(dtype=float) * 6.0
    high_legal = high.loc[high["is_legal_ball"], "team_runs_ball"].to_numpy(dtype=float) * 6.0
    rr_low = float(low["team_runs_ball"].sum() / max(low["is_legal_ball"].sum(), 1) * 6.0)
    rr_high = float(high["team_runs_ball"].sum() / max(high["is_legal_ball"].sum(), 1) * 6.0)
    _, p_rr = ttest_ind(low_legal, high_legal, equal_var=False)

    # Dot%, Boundary%, Wicket rate per 100 balls
    n_low, n_high = len(low), len(high)
    dot_low = float(low["is_dot_team"].mean() * 100.0)
    dot_high = float(high["is_dot_team"].mean() * 100.0)
    p_dot = _two_prop_ztest(int(low["is_dot_team"].sum()), n_low, int(high["is_dot_team"].sum()), n_high)

    bnd_low = float(low["is_boundary"].mean() * 100.0)
    bnd_high = float(high["is_boundary"].mean() * 100.0)
    p_bnd = _two_prop_ztest(int(low["is_boundary"].sum()), n_low, int(high["is_boundary"].sum()), n_high)

    wkt_low = float(low["is_valid_wicket"].mean() * 100.0)
    wkt_high = float(high["is_valid_wicket"].mean() * 100.0)
    p_wkt = _two_prop_ztest(
        int(low["is_valid_wicket"].sum()), n_low, int(high["is_valid_wicket"].sum()), n_high
    )

    p_vals = [float(p_rr), p_dot, p_bnd, p_wkt]
    return {
        "n_low": int(n_low),
        "n_high": int(n_high),
        "metrics": {
            "run_rate": {"low": rr_low, "high": rr_high, "p_value": float(p_rr)},
            "dot_pct": {"low": dot_low, "high": dot_high, "p_value": p_dot},
            "boundary_pct": {"low": bnd_low, "high": bnd_high, "p_value": p_bnd},
            "wicket_rate_per_100": {"low": wkt_low, "high": wkt_high, "p_value": p_wkt},
        },
        "any_significant": bool(min(p_vals) <= 0.05),
    }


def _split_corr(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    ns_a: pd.DataFrame,
    ns_b: pd.DataFrame,
    player_dir: pd.DataFrame,
    kind: str,
    cfg: PipelineConfig,
) -> Dict[str, float | int | bool]:
    relaxed_cfg = replace(
        cfg,
        min_total_balls=max(60, cfg.min_total_balls // 2),
        min_hp_balls=max(15, cfg.min_hp_balls // 2),
        min_hp_appearances=max(3, cfg.min_hp_appearances // 2),
        min_eligible_pool=0,
    )
    if df_a.empty or df_b.empty:
        return {"n_common": 0, "spearman_rho": float("nan"), "p_value": float("nan"), "pass": False}

    ra = rank_players(df_a, ns_a, player_dir, kind, relaxed_cfg, enforce_pool_guard=False)
    rb = rank_players(df_b, ns_b, player_dir, kind, relaxed_cfg, enforce_pool_guard=False)
    if ra.empty or rb.empty:
        return {"n_common": 0, "spearman_rho": float("nan"), "p_value": float("nan"), "pass": False}

    joined = ra[["player_id", "composite_score", "p_rvae_shrunk"]].merge(
        rb[["player_id", "composite_score", "p_rvae_shrunk"]],
        on="player_id",
        suffixes=("_a", "_b"),
    )
    if len(joined) < 5:
        return {"n_common": int(len(joined)), "spearman_rho": float("nan"), "p_value": float("nan"), "pass": False}

    rho_comp, p_comp = spearmanr(joined["composite_score_a"], joined["composite_score_b"])
    rho_p, p_p = spearmanr(joined["p_rvae_shrunk_a"], joined["p_rvae_shrunk_b"])
    return {
        "n_common": int(len(joined)),
        "spearman_rho": float(rho_comp),
        "p_value": float(p_comp),
        "p_rvae_spearman_rho": float(rho_p),
        "p_rvae_p_value": float(p_p),
        "pass": bool(rho_comp >= cfg.min_split_rho),
        "p_rvae_pass": bool(rho_p >= cfg.min_split_rho),
    }


def evaluate_split_half_reliability(
    df_valued: pd.DataFrame,
    ns_events: pd.DataFrame,
    player_dir: pd.DataFrame,
    cfg: PipelineConfig,
) -> Dict[str, object]:
    """Check 3: Temporal (2022–24 vs 2025–26) and Odd/Even match_id split rank stability."""
    t_a_mask = df_valued["match_year"] <= 2024
    t_b_mask = df_valued["match_year"] >= 2025
    ns_t_a = ns_events.loc[ns_events["match_id"].isin(set(df_valued.loc[t_a_mask, "match_id"]))] if not ns_events.empty else ns_events
    ns_t_b = ns_events.loc[ns_events["match_id"].isin(set(df_valued.loc[t_b_mask, "match_id"]))] if not ns_events.empty else ns_events

    o_a_mask = (df_valued["match_id"] % 2) == 1
    o_b_mask = (df_valued["match_id"] % 2) == 0
    ns_o_a = ns_events.loc[ns_events["match_id"].isin(set(df_valued.loc[o_a_mask, "match_id"]))] if not ns_events.empty else ns_events
    ns_o_b = ns_events.loc[ns_events["match_id"].isin(set(df_valued.loc[o_b_mask, "match_id"]))] if not ns_events.empty else ns_events

    out: Dict[str, object] = {}
    for kind in ("batter", "bowler"):
        out[kind] = {
            "temporal_22_24_vs_25_26": _split_corr(
                df_valued.loc[t_a_mask], df_valued.loc[t_b_mask], ns_t_a, ns_t_b, player_dir, kind, cfg
            ),
            "odd_vs_even_matches": _split_corr(
                df_valued.loc[o_a_mask], df_valued.loc[o_b_mask], ns_o_a, ns_o_b, player_dir, kind, cfg
            ),
        }
    return out


def compute_bootstrap_cis(
    df_valued: pd.DataFrame,
    ns_events: pd.DataFrame,
    ranked_tbl: pd.DataFrame,
    kind: str,
    cfg: PipelineConfig,
) -> pd.DataFrame:
    """Check 4: Match-clustered bootstrap (ranking stage only; WP/RVAE held fixed)."""
    if ranked_tbl.empty:
        return pd.DataFrame()

    is_bat = kind == "batter"
    sub = df_valued.loc[df_valued["is_batter_ball"]].copy() if is_bat else df_valued.copy()
    id_col = "striker_id" if is_bat else "bowler_id"
    rvae_col = "rvae_bat" if is_bat else "rvae_bowl"
    elig_ball_col = "is_batter_ball" if is_bat else "is_legal_ball"

    pids = ranked_tbl["player_id"].to_numpy()
    pid_to_idx = {int(pid): i for i, pid in enumerate(pids)}
    sub = sub.loc[sub[id_col].isin(pid_to_idx)].copy()
    sub["p_idx"] = sub[id_col].map(pid_to_idx).astype(int)

    match_ids = np.sort(df_valued["match_id"].unique())
    mid_to_idx = {int(m): j for j, m in enumerate(match_ids)}
    sub["m_idx"] = sub["match_id"].map(mid_to_idx).astype(int)
    sub["w_rvae"] = sub["obs_weight"] * sub[rvae_col]
    sub["elig_ball"] = sub[elig_ball_col].astype(int)

    n_p, n_m = len(pids), len(match_ids)
    B_w = np.zeros((n_p, n_m), dtype=float)
    B_wy = np.zeros((n_p, n_m), dtype=float)
    P_w = np.zeros((n_p, n_m), dtype=float)
    P_wy = np.zeros((n_p, n_m), dtype=float)
    A_w = np.zeros((n_p, n_m), dtype=float)
    A_wy = np.zeros((n_p, n_m), dtype=float)
    A_flag = np.zeros((n_p, n_m), dtype=float)

    base_agg = sub.loc[~sub["is_high_pressure"]].groupby(["p_idx", "m_idx"], as_index=False).agg(
        w=("obs_weight", "sum"), wy=("w_rvae", "sum")
    )
    if not base_agg.empty:
        B_w[base_agg["p_idx"].to_numpy(), base_agg["m_idx"].to_numpy()] = base_agg["w"].to_numpy()
        B_wy[base_agg["p_idx"].to_numpy(), base_agg["m_idx"].to_numpy()] = base_agg["wy"].to_numpy()

    hp_agg = sub.loc[sub["is_high_pressure"]].groupby(["p_idx", "m_idx"], as_index=False).agg(
        w=("obs_weight", "sum"),
        wy=("w_rvae", "sum"),
        balls=("elig_ball", "sum"),
        rows=("p_idx", "size"),
    )
    if not hp_agg.empty:
        pi = hp_agg["p_idx"].to_numpy()
        mi = hp_agg["m_idx"].to_numpy()
        P_w[pi, mi] = hp_agg["w"].to_numpy()
        P_wy[pi, mi] = hp_agg["wy"].to_numpy()

        cnt = hp_agg["balls"] if is_bat else hp_agg["rows"]
        valid_mask = cnt.to_numpy() >= cfg.min_balls_per_appearance
        if valid_mask.any():
            A_w[pi[valid_mask], mi[valid_mask]] = hp_agg["w"].to_numpy()[valid_mask]
            A_wy[pi[valid_mask], mi[valid_mask]] = hp_agg["wy"].to_numpy()[valid_mask]
            A_flag[pi[valid_mask], mi[valid_mask]] = 1.0

    if is_bat and not ns_events.empty:
        ns_sub = ns_events.loc[ns_events["player_id"].isin(pid_to_idx) & ns_events["match_id"].isin(mid_to_idx)].copy()
        if not ns_sub.empty:
            ns_sub["p_idx"] = ns_sub["player_id"].map(pid_to_idx).astype(int)
            ns_sub["m_idx"] = ns_sub["match_id"].map(mid_to_idx).astype(int)
            ns_sub["adj"] = ns_sub["obs_weight"] * ns_sub["rvae_bat_penalty"]
            for _, r in ns_sub.iterrows():
                pi_, mi_ = int(r["p_idx"]), int(r["m_idx"])
                if r["is_high_pressure"]:
                    P_wy[pi_, mi_] += float(r["adj"])
                    if A_flag[pi_, mi_] > 0:
                        A_wy[pi_, mi_] += float(r["adj"])
                else:
                    B_wy[pi_, mi_] += float(r["adj"])

    # Precompute appearance means per cell for fast variance computation
    A_mean = np.divide(A_wy, np.maximum(A_w, 1e-12))
    A_w2 = (A_w ** 2) * A_flag

    role_prior = ranked_tbl["role_prior"].to_numpy(dtype=float)[:, None]
    k_b = float(ranked_tbl["k_b_used"].iloc[0])
    k_p = float(ranked_tbl["k_p_used"].iloc[0])

    rng = np.random.default_rng(cfg.random_seed)
    n_iter = cfg.bootstrap_iters
    # Shape: (n_m, n_iter) multinomial cluster counts
    counts = rng.multinomial(n_m, np.full(n_m, 1.0 / n_m), size=n_iter).T.astype(float)

    Bw_b = B_w @ counts
    Bwy_b = B_wy @ counts
    Pw_b = P_w @ counts
    Pwy_b = P_wy @ counts

    b_sh = (Bwy_b + k_b * role_prior) / (Bw_b + k_b)
    p_sh = (Pwy_b + k_p * b_sh) / (Pw_b + k_p)

    W_app = A_w @ counts
    Wy_app = A_wy @ counts
    n_app = A_flag @ counts
    m_bar = np.divide(Wy_app, np.maximum(W_app, 1e-12))

    # Var = (sum w*a^2)/W - m_bar^2
    A_wy2 = (A_w * (A_mean ** 2)) * A_flag
    var_app = np.maximum(np.divide(A_wy2 @ counts, np.maximum(W_app, 1e-12)) - m_bar ** 2, 0.0)
    ess_app = np.divide(W_app ** 2, np.maximum(A_w2 @ counts, 1e-12))
    se_app = np.where((n_app > 1.0) & (W_app > 0.0), np.sqrt(var_app / np.maximum(ess_app, 1.0)), 0.25)
    shrink_w = Pw_b / np.maximum(Pw_b + k_p, 1e-12)
    lcb = p_sh - cfg.lcb_z * shrink_w * se_app

    comp = compute_composite_components(b_sh, p_sh, lcb, cfg)["composite_score"]

    # Ranks within each bootstrap draw (1 = highest)
    order = np.argsort(-comp, axis=0)
    ranks = np.empty_like(order)
    col_idx = np.arange(n_iter)[None, :]
    ranks[order, col_idx] = np.arange(1, n_p + 1)[:, None]
    top10_prob = (ranks <= 10).mean(axis=1)

    ci_low = np.quantile(comp, 0.05, axis=1)
    ci_high = np.quantile(comp, 0.95, axis=1)

    return pd.DataFrame(
        {
            "player_id": pids,
            "ci90_low": ci_low,
            "ci90_high": ci_high,
            "top10_boot_prob": top10_prob,
        }
    )


def evaluate_sensitivity(
    df_valued: pd.DataFrame,
    ns_events: pd.DataFrame,
    player_dir: pd.DataFrame,
    default_bat: pd.DataFrame,
    default_bowl: pd.DataFrame,
    cfg: PipelineConfig,
) -> Tuple[pd.DataFrame, Dict[str, set[int]]]:
    """Check 5: Compare Top-10 Jaccard & Spearman rho across 5 parameter/scope perturbations."""
    variants = [
        ("hp_top_20pct", {"hp_q": 0.80, "shrink": 1.0, "ipl_only": False}),
        ("hp_top_30pct", {"hp_q": 0.70, "shrink": 1.0, "ipl_only": False}),
        ("shrink_0.5x", {"hp_q": cfg.high_pressure_quantile, "shrink": 0.5, "ipl_only": False}),
        ("shrink_2.0x", {"hp_q": cfg.high_pressure_quantile, "shrink": 2.0, "ipl_only": False}),
        ("ipl_only", {"hp_q": cfg.high_pressure_quantile, "shrink": 1.0, "ipl_only": True}),
    ]

    def_tbls = {"batter": default_bat, "bowler": default_bowl}
    def_sets = {
        "batter": set(default_bat.head(10)["player_id"].tolist()),
        "bowler": set(default_bowl.head(10)["player_id"].tolist()),
    }

    rows: List[dict] = []
    robust_counts: Dict[str, Dict[int, int]] = {"batter": {}, "bowler": {}}

    for v_name, spec in variants:
        v_df = df_valued.copy()
        v_ns = ns_events.copy()
        if spec["ipl_only"]:
            v_df = v_df.loc[v_df["comp_tier"] == "IPL"].copy()
            ipl_mids = set(v_df["match_id"].unique())
            if not v_ns.empty:
                v_ns = v_ns.loc[v_ns["match_id"].isin(ipl_mids)].copy()
            if not v_df.empty:
                v_df["pressure_index"] = v_df.groupby("innings")["raw_pressure"].transform(
                    lambda s: _pct_rank(s.to_numpy())
                )

        if not v_df.empty:
            v_df["is_high_pressure"] = v_df["pressure_index"] >= spec["hp_q"]
            if {"nonstriker_out", "dismissed_player_id_clean", "wicket_cost"}.issubset(v_df.columns):
                v_ns = extract_nonstriker_runout_events(v_df)

        v_cfg = replace(
            cfg,
            high_pressure_quantile=spec["hp_q"],
            shrinkage_scale=spec["shrink"],
            min_total_balls=max(60, cfg.min_total_balls // 2) if spec["ipl_only"] else cfg.min_total_balls,
            min_hp_balls=max(20, cfg.min_hp_balls // 2) if spec["ipl_only"] else cfg.min_hp_balls,
            min_hp_appearances=max(4, cfg.min_hp_appearances // 2) if spec["ipl_only"] else cfg.min_hp_appearances,
            min_eligible_pool=0,
        )

        for kind in ("batter", "bowler"):
            if v_df.empty:
                rows.append({"variant": v_name, "kind": kind, "n_eligible": 0, "top10_jaccard": 0.0, "spearman_rho": float("nan")})
                continue
            v_tbl = rank_players(
                v_df,
                v_ns,
                player_dir,
                kind,
                v_cfg,
                enforce_pool_guard=False,
            )
            top10 = set(v_tbl.head(10)["player_id"].tolist())
            for pid in top10:
                robust_counts[kind][int(pid)] = robust_counts[kind].get(int(pid), 0) + 1

            union_len = len(def_sets[kind] | top10)
            jaccard = len(def_sets[kind] & top10) / union_len if union_len > 0 else 0.0

            joined = def_tbls[kind][["player_id", "composite_score"]].merge(
                v_tbl[["player_id", "composite_score"]], on="player_id", suffixes=("_def", "_var")
            )
            rho = (
                float(spearmanr(joined["composite_score_def"], joined["composite_score_var"]).statistic)
                if len(joined) >= 5
                else float("nan")
            )
            rows.append(
                {
                    "variant": v_name,
                    "kind": kind,
                    "n_eligible": int(len(v_tbl)),
                    "top10_overlap": int(len(def_sets[kind] & top10)),
                    "top10_jaccard": float(jaccard),
                    "spearman_rho": rho,
                }
            )

    robust_ids = {
        kind: {pid for pid, cnt in counts.items() if cnt >= 4}
        for kind, counts in robust_counts.items()
    }
    return pd.DataFrame(rows), robust_ids
