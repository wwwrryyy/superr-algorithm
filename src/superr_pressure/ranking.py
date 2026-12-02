"""Empirical Bayes shrinkage, gated uplift, consistency, eligibility, and Top-10 ranking."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .config import PipelineConfig


class InsufficientPoolError(RuntimeError):
    """Raised when eligible player pool falls below cfg.min_eligible_pool."""


def _zscore_2d(mat: np.ndarray) -> np.ndarray:
    """Column-wise z-score across axis=0."""
    mean = mat.mean(axis=0, keepdims=True)
    std = mat.std(axis=0, ddof=0, keepdims=True)
    safe_std = np.where(std < 1e-12, 1.0, std)
    out = (mat - mean) / safe_std
    return np.where(std < 1e-12, 0.0, out)


def _zscore(s: pd.Series) -> pd.Series:
    arr = s.to_numpy(dtype=float)
    return pd.Series(_zscore_2d(arr[:, None])[:, 0], index=s.index, dtype=float)


def compute_composite_components(
    b_sh: np.ndarray,
    p_sh: np.ndarray,
    lcb_sh: np.ndarray,
    cfg: PipelineConfig,
) -> Dict[str, np.ndarray]:
    """Compute Galton regression-adjusted gated uplift, z-scores, and 3-pillar composite."""
    n_p = b_sh.shape[0]
    q25 = np.quantile(b_sh, 0.25, axis=0, keepdims=True)
    q50 = np.quantile(b_sh, 0.50, axis=0, keepdims=True)
    gate = np.clip((b_sh - q25) / np.maximum(q50 - q25, 1e-9), 0.0, 1.0)

    b_mean = b_sh.mean(axis=0, keepdims=True)
    p_mean = p_sh.mean(axis=0, keepdims=True)
    b_cent = b_sh - b_mean
    p_cent = p_sh - p_mean
    var_b = np.mean(b_cent ** 2, axis=0, keepdims=True)
    cov_bp = np.mean(b_cent * p_cent, axis=0, keepdims=True)
    valid_fit = (n_p >= 5) & (var_b > 1e-9)
    slope = np.where(valid_fit, np.clip(cov_bp / np.maximum(var_b, 1e-12), 0.0, 1.0), 1.0)
    intercept = np.where(valid_fit, p_mean - slope * b_mean, 0.0)

    expected_p = intercept + slope * b_sh
    delta_raw = p_sh - b_sh
    delta_resid = p_sh - expected_p
    delta_gated = np.where(delta_resid > 0.0, gate * delta_resid, delta_resid)

    z_p = _zscore_2d(p_sh)
    z_d = _zscore_2d(delta_gated)
    z_c = _zscore_2d(lcb_sh)
    composite = cfg.weight_p_rvae * z_p + cfg.weight_delta * z_d + cfg.weight_consistency * z_c
    return {
        "gate_weight": gate,
        "expected_p": expected_p,
        "delta_raw": delta_raw,
        "delta_resid": delta_resid,
        "delta_gated": delta_gated,
        "consistency_score": z_c,
        "composite_score": composite,
    }


def _estimate_mom_k(
    means: np.ndarray,
    weights: np.ndarray,
    within_vars: np.ndarray,
    default_k: float,
    scale: float,
    min_weight_for_fit: float = 80.0,
) -> float:
    """Estimate Empirical Bayes shrinkage k = sigma_within^2 / tau_between^2 via MoM."""
    mask = (weights >= min_weight_for_fit) & np.isfinite(means) & np.isfinite(within_vars)
    if mask.sum() < 10:
        return float(default_k * scale)

    m = means[mask]
    w = weights[mask]
    v = within_vars[mask]

    sigma_within2 = float(np.average(v, weights=w))
    if sigma_within2 <= 1e-9:
        return float(default_k * scale)

    obs_between_var = float(np.var(m, ddof=1))
    mean_sampling_err = float(np.mean(sigma_within2 / np.maximum(w, 1.0)))
    tau_between2 = obs_between_var - mean_sampling_err
    if tau_between2 <= 1e-9:
        # Sampling noise exceeds observed spread -> apply strong upper-bound shrinkage
        return float(4.0 * default_k * scale)

    k_raw = sigma_within2 / tau_between2
    k_bounded = float(np.clip(k_raw, 0.25 * default_k, 4.0 * default_k))
    return float(k_bounded * scale)


def _assign_batter_roles(df_bat: pd.DataFrame) -> pd.Series:
    ord_num = pd.to_numeric(df_bat["batting_order"], errors="coerce").fillna(5.0)
    tmp = pd.DataFrame(
        {
            "player_id": df_bat["striker_id"].to_numpy(),
            "w_ord": ord_num.to_numpy(dtype=float) * df_bat["obs_weight"].to_numpy(dtype=float),
            "w": df_bat["obs_weight"].to_numpy(dtype=float),
        }
    )
    agg = tmp.groupby("player_id", as_index=False).sum()
    mean_ord = agg["w_ord"] / np.maximum(agg["w"], 1e-9)
    roles = np.where(mean_ord <= 3.5, "TOP", np.where(mean_ord <= 5.5, "MIDDLE", "FINISHER"))
    return pd.Series(roles, index=agg["player_id"])


def _assign_bowler_roles(df_bowl: pd.DataFrame) -> pd.Series:
    tmp = df_bowl[["bowler_id", "phase", "pace_or_spin", "obs_weight"]].copy()
    tmp["pos"] = tmp["pace_or_spin"].fillna("Unknown").astype(str)
    phase_w = tmp.groupby(["bowler_id", "phase"], as_index=False)["obs_weight"].sum()
    dom_phase = phase_w.sort_values("obs_weight", ascending=False).drop_duplicates("bowler_id")
    pos_w = tmp.groupby(["bowler_id", "pos"], as_index=False)["obs_weight"].sum()
    dom_pos = pos_w.sort_values("obs_weight", ascending=False).drop_duplicates("bowler_id")
    merged = dom_phase[["bowler_id", "phase"]].merge(dom_pos[["bowler_id", "pos"]], on="bowler_id")
    merged["role"] = merged["phase"] + "_" + merged["pos"]
    return pd.Series(merged["role"].to_numpy(), index=merged["bowler_id"])


def rank_players(
    df_valued: pd.DataFrame,
    nonstriker_runout_events: pd.DataFrame,
    player_directory: pd.DataFrame,
    kind: str,
    cfg: PipelineConfig,
    enforce_pool_guard: bool = True,
) -> pd.DataFrame:
    """Compute shrunk baseline/pressure scores, gated uplift, consistency, and rankings."""
    if kind not in ("batter", "bowler"):
        raise ValueError(f"Unsupported kind={kind!r}; expected 'batter' or 'bowler'.")

    is_bat = kind == "batter"
    if is_bat:
        sub = df_valued.loc[df_valued["is_batter_ball"]].copy()
        id_col = "striker_id"
        rvae_col = "rvae_bat"
        elig_ball_col = "is_batter_ball"
        roles_map = _assign_batter_roles(sub)
        default_kb, default_kp = cfg.default_kb_bat, cfg.default_kp_bat
    else:
        sub = df_valued.copy()
        id_col = "bowler_id"
        rvae_col = "rvae_bowl"
        elig_ball_col = "is_legal_ball"
        roles_map = _assign_bowler_roles(sub)
        default_kb, default_kp = cfg.default_kb_bowl, cfg.default_kp_bowl

    sub = sub.rename(columns={id_col: "player_id", rvae_col: "rvae"}).copy()
    sub["w_rvae"] = sub["obs_weight"] * sub["rvae"]
    sub["w_rvae2"] = sub["obs_weight"] * (sub["rvae"] ** 2)
    sub["elig_ball_flag"] = sub[elig_ball_col].astype(int)
    sub["hp_elig_ball_flag"] = (sub["is_high_pressure"] & sub[elig_ball_col]).astype(int)

    # Non-striker run-out numerator adjustments (do not add balls faced)
    if is_bat and not nonstriker_runout_events.empty:
        ns_base = (
            nonstriker_runout_events.loc[~nonstriker_runout_events["is_high_pressure"]]
            .assign(adj=lambda d: d["obs_weight"] * d["rvae_bat_penalty"])
            .groupby("player_id")["adj"]
            .sum()
        )
        ns_hp = (
            nonstriker_runout_events.loc[nonstriker_runout_events["is_high_pressure"]]
            .assign(adj=lambda d: d["obs_weight"] * d["rvae_bat_penalty"])
            .groupby("player_id")["adj"]
            .sum()
        )
    else:
        ns_base = pd.Series(dtype=float)
        ns_hp = pd.Series(dtype=float)

    base_sub = sub.loc[~sub["is_high_pressure"]]
    hp_sub = sub.loc[sub["is_high_pressure"]]

    # Player-level baseline & pressure aggregations
    def _agg_regime(reg_df: pd.DataFrame, prefix: str) -> pd.DataFrame:
        g = reg_df.groupby("player_id", as_index=False).agg(
            balls=("elig_ball_flag", "sum"),
            rows=("player_id", "size"),
            w_sum=("obs_weight", "sum"),
            wy_sum=("w_rvae", "sum"),
            wy2_sum=("w_rvae2", "sum"),
            runs=("batter_runs_ball" if is_bat else "bowler_runs_conceded", "sum"),
            dots=("is_dot_batter" if is_bat else "is_dot_bowler", "sum"),
            boundaries=("is_boundary", "sum"),
            wkts=("striker_out" if is_bat else "bowler_wicket", "sum"),
        )
        return g.rename(columns={c: f"{prefix}_{c}" for c in g.columns if c != "player_id"})

    agg_base = _agg_regime(base_sub, "base")
    agg_hp = _agg_regime(hp_sub, "hp")

    all_pids = pd.DataFrame({"player_id": sorted(sub["player_id"].unique())})
    tbl = all_pids.merge(agg_base, on="player_id", how="left").merge(agg_hp, on="player_id", how="left")
    for col in tbl.columns:
        if col != "player_id":
            tbl[col] = tbl[col].fillna(0.0)

    if is_bat:
        tbl["base_wy_sum"] = tbl["base_wy_sum"] + tbl["player_id"].map(ns_base).fillna(0.0)
        tbl["hp_wy_sum"] = tbl["hp_wy_sum"] + tbl["player_id"].map(ns_hp).fillna(0.0)

    tbl["primary_role"] = tbl["player_id"].map(roles_map).fillna("UNKNOWN")
    tbl["total_balls"] = (tbl["base_balls"] + tbl["hp_balls"]).astype(int)
    tbl["hp_balls_int"] = tbl["hp_balls"].astype(int)

    # Raw means & within-player variance
    tbl["b_raw"] = np.where(tbl["base_w_sum"] > 0, tbl["base_wy_sum"] / tbl["base_w_sum"], 0.0)
    tbl["p_raw"] = np.where(tbl["hp_w_sum"] > 0, tbl["hp_wy_sum"] / tbl["hp_w_sum"], 0.0)
    tbl["b_var"] = np.maximum(
        np.where(tbl["base_w_sum"] > 0, tbl["base_wy2_sum"] / tbl["base_w_sum"] - tbl["b_raw"] ** 2, 0.0),
        0.0,
    )
    tbl["p_var"] = np.maximum(
        np.where(tbl["hp_w_sum"] > 0, tbl["hp_wy2_sum"] / tbl["hp_w_sum"] - tbl["p_raw"] ** 2, 0.0),
        0.0,
    )

    # Role priors for baseline shrinkage
    role_priors: Dict[str, float] = {}
    global_base_prior = float(tbl["base_wy_sum"].sum() / max(tbl["base_w_sum"].sum(), 1e-9))
    for role, rg in tbl.groupby("primary_role"):
        rw = float(rg["base_w_sum"].sum())
        role_priors[str(role)] = float((rg["base_wy_sum"].sum() + 200.0 * global_base_prior) / (rw + 200.0))
    tbl["role_prior"] = tbl["primary_role"].map(role_priors).fillna(global_base_prior)

    k_b = _estimate_mom_k(
        tbl["b_raw"].to_numpy(),
        tbl["base_w_sum"].to_numpy(),
        tbl["b_var"].to_numpy(),
        default_kb,
        cfg.shrinkage_scale,
    )
    k_p = _estimate_mom_k(
        tbl["p_raw"].to_numpy(),
        tbl["hp_w_sum"].to_numpy(),
        tbl["p_var"].to_numpy(),
        default_kp,
        cfg.shrinkage_scale,
    )

    tbl["b_rvae_shrunk"] = (tbl["base_wy_sum"] + k_b * tbl["role_prior"]) / (tbl["base_w_sum"] + k_b)
    tbl["p_rvae_shrunk"] = (tbl["hp_wy_sum"] + k_p * tbl["b_rvae_shrunk"]) / (tbl["hp_w_sum"] + k_p)
    tbl["k_b_used"] = k_b
    tbl["k_p_used"] = k_p

    # Consistency over pressure appearances (>= min_balls_per_appearance HP balls per match)
    app_df = (
        hp_sub.groupby(["player_id", "match_id"], as_index=False)
        .agg(
            app_balls=("hp_elig_ball_flag", "sum"),
            app_rows=("player_id", "size"),
            app_w=("obs_weight", "sum"),
            app_wy=("w_rvae", "sum"),
        )
    )
    # Count distinct balls in match appearance: batter balls for batters, total deliveries for bowlers
    ball_count_col = "app_balls" if is_bat else "app_rows"
    valid_apps = app_df.loc[app_df[ball_count_col] >= cfg.min_balls_per_appearance].copy()
    valid_apps["app_mean"] = valid_apps["app_wy"] / np.maximum(valid_apps["app_w"], 1e-9)

    if is_bat and not nonstriker_runout_events.empty:
        ns_match = (
            nonstriker_runout_events.loc[nonstriker_runout_events["is_high_pressure"]]
            .assign(adj=lambda d: d["obs_weight"] * d["rvae_bat_penalty"])
            .groupby(["player_id", "match_id"], as_index=False)["adj"]
            .sum()
        )
        valid_apps = valid_apps.merge(ns_match, on=["player_id", "match_id"], how="left")
        valid_apps["app_mean"] = (valid_apps["app_wy"] + valid_apps["adj"].fillna(0.0)) / np.maximum(
            valid_apps["app_w"], 1e-9
        )

    cons_rows = []
    for pid, g in valid_apps.groupby("player_id"):
        w_m = g["app_w"].to_numpy(dtype=float)
        a_m = g["app_mean"].to_numpy(dtype=float)
        w_tot = float(w_m.sum())
        m_mean = float(np.sum(w_m * a_m) / max(w_tot, 1e-9))
        if len(a_m) > 1 and w_tot > 0:
            var_m = float(np.sum(w_m * (a_m - m_mean) ** 2) / w_tot)
            ess = (w_tot ** 2) / max(float(np.sum(w_m ** 2)), 1e-9)
            se_m = float(np.sqrt(max(var_m, 0.0) / max(ess, 1.0)))
        else:
            se_m = 0.25
        hit_rate = float(np.sum(w_m * (a_m > 0).astype(float)) / max(w_tot, 1e-9))
        cons_rows.append(
            {
                "player_id": pid,
                "hp_appearances": int(len(g)),
                "se_match_rvae": se_m,
                "positive_match_hit_rate": hit_rate,
            }
        )
    cons_tbl = (
        pd.DataFrame(cons_rows)
        if cons_rows
        else pd.DataFrame(columns=["player_id", "hp_appearances", "se_match_rvae", "positive_match_hit_rate"])
    )
    tbl = tbl.merge(cons_tbl, on="player_id", how="left").fillna(
        {"hp_appearances": 0, "se_match_rvae": 0.25, "positive_match_hit_rate": 0.0}
    )
    tbl["hp_appearances"] = tbl["hp_appearances"].astype(int)
    shrink_w = tbl["hp_w_sum"] / np.maximum(tbl["hp_w_sum"] + k_p, 1e-12)
    tbl["lcb_match_rvae"] = tbl["p_rvae_shrunk"] - cfg.lcb_z * shrink_w * tbl["se_match_rvae"]

    # Eligibility filter & pool guard (uniform across all players)
    elig_mask = (
        (tbl["total_balls"] >= cfg.min_total_balls)
        & (tbl["hp_balls_int"] >= cfg.min_hp_balls)
        & (tbl["hp_appearances"] >= cfg.min_hp_appearances)
    )
    elig = tbl.loc[elig_mask].copy()

    if enforce_pool_guard and len(elig) < cfg.min_eligible_pool:
        raise InsufficientPoolError(
            f"Eligible {kind} pool has {len(elig)} players, below required min_eligible_pool={cfg.min_eligible_pool}."
        )
    if elig.empty:
        return elig

    comp = compute_composite_components(
        elig["b_rvae_shrunk"].to_numpy(dtype=float)[:, None],
        elig["p_rvae_shrunk"].to_numpy(dtype=float)[:, None],
        elig["lcb_match_rvae"].to_numpy(dtype=float)[:, None],
        cfg,
    )
    for col in ("delta_raw", "expected_p", "delta_resid", "gate_weight", "delta_gated", "consistency_score", "composite_score"):
        elig[col] = comp[col][:, 0]

    # Reportable traditional diagnostics (SR/Boundary% for batters; Economy/Dot% for bowlers)
    if is_bat:
        elig["base_sr_or_econ"] = 100.0 * elig["base_runs"] / np.maximum(elig["base_balls"], 1.0)
        elig["hp_sr_or_econ"] = 100.0 * elig["hp_runs"] / np.maximum(elig["hp_balls"], 1.0)
        elig["base_boundary_or_dot_pct"] = 100.0 * elig["base_boundaries"] / np.maximum(elig["base_balls"], 1.0)
        elig["hp_boundary_or_dot_pct"] = 100.0 * elig["hp_boundaries"] / np.maximum(elig["hp_balls"], 1.0)
    else:
        elig["base_sr_or_econ"] = 6.0 * elig["base_runs"] / np.maximum(elig["base_balls"], 1.0)
        elig["hp_sr_or_econ"] = 6.0 * elig["hp_runs"] / np.maximum(elig["hp_balls"], 1.0)
        elig["base_boundary_or_dot_pct"] = 100.0 * elig["base_dots"] / np.maximum(elig["base_rows"], 1.0)
        elig["hp_boundary_or_dot_pct"] = 100.0 * elig["hp_dots"] / np.maximum(elig["hp_rows"], 1.0)

    elig = elig.merge(player_directory, on="player_id", how="left").fillna(
        {"player_name": "Unknown", "teams": ""}
    )
    elig = elig.sort_values(
        ["composite_score", "p_rvae_shrunk", "hp_balls_int"], ascending=[False, False, False]
    ).reset_index(drop=True)
    elig["rank"] = np.arange(1, len(elig) + 1)
    elig["hp_balls"] = elig["hp_balls_int"]
    return elig
