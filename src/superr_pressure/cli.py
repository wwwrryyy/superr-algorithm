"""End-to-end deterministic CLI entry point for SupeRR Selector Round 1."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

from .config import PipelineConfig
from .ingest import load_and_clean_data
from .pressure import compute_pressure_index
from .ranking import rank_players
from .reporting import export_all_artifacts
from .state import reconstruct_match_state
from .validation import (
    compute_bootstrap_cis,
    evaluate_regime_divergence,
    evaluate_sensitivity,
    evaluate_split_half_reliability,
    evaluate_wp_calibration,
)
from .valuation import compute_rvae


def run_pipeline(cfg: PipelineConfig) -> Dict[str, object]:
    """Execute full ingestion -> state -> pressure -> RVAE -> ranking -> validation -> reporting."""
    ingested = load_and_clean_data(cfg)
    state_df = reconstruct_match_state(ingested.deliveries)
    pressure_res = compute_pressure_index(state_df, cfg)
    val_res = compute_rvae(pressure_res.deliveries, cfg)

    bat_tbl = rank_players(
        val_res.deliveries,
        val_res.nonstriker_runout_events,
        ingested.player_directory,
        kind="batter",
        cfg=cfg,
        enforce_pool_guard=True,
    )
    bowl_tbl = rank_players(
        val_res.deliveries,
        val_res.nonstriker_runout_events,
        ingested.player_directory,
        kind="bowler",
        cfg=cfg,
        enforce_pool_guard=True,
    )

    wp_cal = evaluate_wp_calibration(val_res.deliveries, cfg)
    reg_div = evaluate_regime_divergence(val_res.deliveries)
    if not reg_div["any_significant"]:
        raise RuntimeError("Regime divergence check failed: High-Pressure vs Baseline showed no statistical difference.")

    split_half = evaluate_split_half_reliability(
        val_res.deliveries, val_res.nonstriker_runout_events, ingested.player_directory, cfg
    )
    boot_bat = compute_bootstrap_cis(
        val_res.deliveries,
        val_res.nonstriker_runout_events,
        bat_tbl,
        kind="batter",
        cfg=cfg,
    )
    boot_bowl = compute_bootstrap_cis(
        val_res.deliveries,
        val_res.nonstriker_runout_events,
        bowl_tbl,
        kind="bowler",
        cfg=cfg,
    )
    sens_df, robust_ids = evaluate_sensitivity(
        val_res.deliveries,
        val_res.nonstriker_runout_events,
        ingested.player_directory,
        bat_tbl,
        bowl_tbl,
        cfg,
    )

    validation_metrics = {
        "eligible_pool": {
            "batters": int(len(bat_tbl)),
            "bowlers": int(len(bowl_tbl)),
        },
        "context_cell_size_stats": val_res.cell_size_stats,
        "wp_calibration": wp_cal,
        "regime_divergence": reg_div,
        "split_half": split_half,
    }

    export_all_artifacts(
        cfg=cfg,
        matches_clean=ingested.matches,
        val_result=val_res,
        bat_tbl=bat_tbl,
        bowl_tbl=bowl_tbl,
        validation_metrics=validation_metrics,
        boot_bat=boot_bat,
        boot_bowl=boot_bowl,
        sens_df=sens_df,
        robust_ids=robust_ids,
    )
    return {
        "batters": bat_tbl,
        "bowlers": bowl_tbl,
        "validation": validation_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SupeRR Selector Season 2 Round 1 Pipeline")
    parser.add_argument("--data-dir", type=Path, default=Path("Data Pack"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    args = parser.parse_args()

    cfg = PipelineConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        bootstrap_iters=args.bootstrap_iters,
    )
    res = run_pipeline(cfg)
    print(f"Eligible Pool -> Batters: {len(res['batters'])}, Bowlers: {len(res['bowlers'])}")
    print_cols = [
        "rank",
        "player_name",
        "primary_role",
        "composite_score",
        "p_rvae_shrunk",
        "b_rvae_shrunk",
        "delta_gated",
        "lcb_match_rvae",
        "total_balls",
        "hp_balls",
        "hp_appearances",
    ]
    print("\nTop 10 Batters:")
    print(res["batters"].head(10)[print_cols].to_string(index=False))
    print("\nTop 10 Bowlers:")
    print(res["bowlers"].head(10)[print_cols].to_string(index=False))


if __name__ == "__main__":
    main()
