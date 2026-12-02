"""Situation-conditioned expected runs/wickets, state-dependent wicket cost, and RVAE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import PipelineConfig


@dataclass
class ValuationResult:
    """Delivery-level RVAE, non-striker run-out adjustments, and context diagnostics."""

    deliveries: pd.DataFrame
    wicket_cost_table: pd.DataFrame
    nonstriker_runout_events: pd.DataFrame
    cell_size_stats: Dict[str, float]


def estimate_wicket_cost(df_state: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Estimate unconstrained marginal remaining-innings run drop V_W(phase, wkt_band) from Innings 1."""
    # Use Innings 1 decisive matches so Innings 2 target-capping does not censor remaining runs.
    dec = df_state.loc[(df_state["match_status"] == "decisive") & (df_state["innings"] == 1)].copy()
    if dec.empty:
        dec = df_state.loc[df_state["innings"] == 1].copy()
    if dec.empty:
        dec = df_state.copy()

    ov_stats = (
        dec.groupby(["overid", "wickets_lost_before"], as_index=False)
        .agg(
            mean_rem=("remaining_innings_runs", "mean"),
            n=("remaining_innings_runs", "size"),
            phase=("phase", "first"),
        )
    )

    next_w = ov_stats[["overid", "wickets_lost_before", "mean_rem", "n"]].rename(
        columns={"wickets_lost_before": "w_next", "mean_rem": "mean_rem_next", "n": "n_next"}
    )
    ov_stats["w_next"] = ov_stats["wickets_lost_before"] + 1
    pairs = ov_stats.merge(next_w, on=["overid", "w_next"], how="inner")

    pairs["diff"] = pairs["mean_rem"] - pairs["mean_rem_next"]
    pairs["pair_weight"] = (pairs["n"] * pairs["n_next"]) / np.maximum(pairs["n"] + pairs["n_next"], 1.0)
    pairs["wkt_band"] = np.where(
        pairs["wickets_lost_before"] <= 2,
        "0-2",
        np.where(pairs["wickets_lost_before"] <= 5, "3-5", "6+"),
    )

    if pairs.empty or pairs["pair_weight"].sum() <= 0:
        global_vw = 10.0
    else:
        raw_global = float(
            np.average(pairs["diff"].clip(0.0, cfg.wicket_cost_max * 1.5), weights=pairs["pair_weight"])
        )
        global_vw = float(np.clip(raw_global, cfg.wicket_cost_min, cfg.wicket_cost_max))

    phase_means: Dict[str, float] = {}
    for ph in ("PP", "MID", "DEATH"):
        sub = pairs[pairs["phase"] == ph]
        w_sum = float(sub["pair_weight"].sum())
        if w_sum > 0:
            val = float((sub["diff"] * sub["pair_weight"]).sum() + cfg.wicket_cost_shrink_m * global_vw) / (
                w_sum + cfg.wicket_cost_shrink_m
            )
        else:
            val = global_vw
        phase_means[ph] = float(np.clip(val, cfg.wicket_cost_min, cfg.wicket_cost_max))

    rows = []
    for ph in ("PP", "MID", "DEATH"):
        parent = phase_means[ph]
        for wb in ("0-2", "3-5", "6+"):
            sub = pairs[(pairs["phase"] == ph) & (pairs["wkt_band"] == wb)]
            w_sum = float(sub["pair_weight"].sum())
            if w_sum > 0:
                val = float((sub["diff"] * sub["pair_weight"]).sum() + cfg.wicket_cost_shrink_m * parent) / (
                    w_sum + cfg.wicket_cost_shrink_m
                )
            else:
                val = parent
            vw_val = float(np.clip(val, cfg.wicket_cost_min, cfg.wicket_cost_max))
            for inn in (1, 2):
                rows.append(
                    {
                        "innings": inn,
                        "phase": ph,
                        "wkt_band": wb,
                        "wicket_cost": vw_val,
                        "pair_weight": w_sum,
                    }
                )
    return pd.DataFrame(rows)


def extract_nonstriker_runout_events(df: pd.DataFrame) -> pd.DataFrame:
    """Extract non-striker run-out penalty events aligned to df['is_high_pressure']."""
    if "nonstriker_out" not in df.columns or "dismissed_player_id_clean" not in df.columns:
        return pd.DataFrame(
            columns=["match_id", "player_id", "is_high_pressure", "obs_weight", "rvae_bat_penalty"]
        )
    ns_mask = df["nonstriker_out"] & df["dismissed_player_id_clean"].notna()
    hp_col = df["is_high_pressure"] if "is_high_pressure" in df.columns else pd.Series(False, index=df.index)
    return pd.DataFrame(
        {
            "match_id": df.loc[ns_mask, "match_id"].to_numpy(),
            "player_id": df.loc[ns_mask, "dismissed_player_id_clean"].astype(int).to_numpy(),
            "is_high_pressure": hp_col.loc[ns_mask].to_numpy(dtype=bool),
            "obs_weight": df.loc[ns_mask, "obs_weight"].to_numpy(dtype=float),
            "rvae_bat_penalty": -df.loc[ns_mask, "wicket_cost"].to_numpy(dtype=float),
        }
    )


def _hierarchical_expected(
    df_fit: pd.DataFrame,
    df_all: pd.DataFrame,
    target_col: str,
    cfg: PipelineConfig,
    extra_root_cols: Tuple[str, ...] = (),
) -> pd.Series:
    """Estimate hierarchically smoothed weighted expectations across situation & venue context."""
    w = df_fit["obs_weight"].to_numpy(dtype=float)
    y = df_fit[target_col].to_numpy(dtype=float)
    w_sum = float(w.sum())
    prior_val = float((w * y).sum() / max(w_sum, 1e-9))

    root_extra = [c for c in extra_root_cols if c in df_fit.columns and c in df_all.columns]
    base_cols = root_extra + ["innings", "phase", "wkt_band"]

    levels: List[Tuple[List[str], float]] = []
    if root_extra:
        levels.append((root_extra, 5.0))
    levels.extend(
        [
            (base_cols, 50.0),
            (base_cols + ["rrr_band"], 100.0),
            (base_cols + ["rrr_band", "comp_tier"], cfg.tier_shrink_m),
            (base_cols + ["rrr_band", "comp_tier", "season_band"], cfg.season_shrink_m),
            (base_cols + ["rrr_band", "comp_tier", "season_band", "venue_id"], cfg.venue_shrink_m),
        ]
    )

    select_cols = root_extra + ["innings", "phase", "wkt_band", "rrr_band", "comp_tier", "season_band", "venue_id"]
    work_fit = df_fit[select_cols].copy()
    work_fit["venue_id"] = work_fit["venue_id"].fillna(-1)
    for col in root_extra:
        work_fit[col] = work_fit[col].fillna("Unknown").astype(str)
    work_fit["_w"] = w
    work_fit["_wy"] = w * y
    work_fit["_parent"] = prior_val

    work_all = df_all[select_cols].copy()
    work_all["venue_id"] = work_all["venue_id"].fillna(-1)
    for col in root_extra:
        work_all[col] = work_all[col].fillna("Unknown").astype(str)
    pred_all = pd.Series(prior_val, index=df_all.index, dtype=float)

    for cols, m_shrink in levels:
        agg = (
            work_fit.groupby(cols, as_index=False, dropna=False)
            .agg(
                _w_sum=("_w", "sum"),
                _wy_sum=("_wy", "sum"),
                _parent_mean=("_parent", "mean"),
            )
        )
        agg["_est"] = (agg["_wy_sum"] + m_shrink * agg["_parent_mean"]) / np.maximum(
            agg["_w_sum"] + m_shrink, 1e-9
        )
        # Update fit parent for next finer level
        merged_fit = work_fit[cols].merge(agg[cols + ["_est"]], on=cols, how="left")
        work_fit["_parent"] = merged_fit["_est"].to_numpy(dtype=float)

        # Map onto all rows, falling back to coarser level prediction where unseen
        merged_all = work_all[cols].merge(agg[cols + ["_est"]], on=cols, how="left")
        est_all = merged_all["_est"].to_numpy(dtype=float)
        pred_all = pd.Series(np.where(np.isnan(est_all), pred_all.to_numpy(), est_all), index=df_all.index)

    return pred_all


def compute_rvae(df_state: pd.DataFrame, cfg: PipelineConfig) -> ValuationResult:
    """Compute situation-conditioned expected runs/wickets, V_W, and delivery RVAE."""
    df = df_state.copy()
    vw_table = estimate_wicket_cost(df, cfg)
    df = df.merge(
        vw_table[["innings", "phase", "wkt_band", "wicket_cost"]],
        on=["innings", "phase", "wkt_band"],
        how="left",
    )

    # Fit batter expectations strictly on batter balls; bowler expectations on all deliveries conditioned on pace/spin
    bat_fit = df.loc[df["is_batter_ball"]].copy()
    df["exp_bat_runs"] = _hierarchical_expected(bat_fit, df, "batter_runs_ball", cfg)
    df["exp_bat_wkt"] = _hierarchical_expected(bat_fit, df, "striker_out", cfg)

    df["exp_bowl_runs"] = _hierarchical_expected(
        df, df, "bowler_runs_conceded", cfg, extra_root_cols=("pace_or_spin",)
    )
    df["exp_bowl_wkt"] = _hierarchical_expected(
        df, df, "bowler_wicket", cfg, extra_root_cols=("pace_or_spin",)
    )

    df["rvae_bat"] = np.where(
        df["is_batter_ball"],
        (df["batter_runs_ball"] - df["exp_bat_runs"])
        - df["wicket_cost"] * (df["striker_out"].astype(float) - df["exp_bat_wkt"]),
        0.0,
    )
    df["rvae_bowl"] = (df["exp_bowl_runs"] - df["bowler_runs_conceded"]) + df["wicket_cost"] * (
        df["bowler_wicket"].astype(float) - df["exp_bowl_wkt"]
    )

    # Non-striker run-outs attributed to dismissed_player_id_clean without penalizing striker
    ns_events = extract_nonstriker_runout_events(df)

    # Finest context cell-size distribution diagnostics
    cell_cols = ["innings", "phase", "wkt_band", "rrr_band", "comp_tier", "season_band", "venue_id"]
    cell_counts = df.groupby(cell_cols, dropna=False).size()
    cell_stats = {
        "n_finest_cells": float(len(cell_counts)),
        "cell_size_min": float(cell_counts.min()) if len(cell_counts) else 0.0,
        "cell_size_p10": float(cell_counts.quantile(0.10)) if len(cell_counts) else 0.0,
        "cell_size_median": float(cell_counts.median()) if len(cell_counts) else 0.0,
        "cell_size_p90": float(cell_counts.quantile(0.90)) if len(cell_counts) else 0.0,
    }

    return ValuationResult(
        deliveries=df,
        wicket_cost_table=vw_table,
        nonstriker_runout_events=ns_events,
        cell_size_stats=cell_stats,
    )
