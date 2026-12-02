"""Export tables, validation JSON, publication charts, and 5-section methodology summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PipelineConfig
from .valuation import ValuationResult


TOP_COLUMNS = [
    "rank",
    "player_id",
    "player_name",
    "teams",
    "primary_role",
    "composite_score",
    "p_rvae_shrunk",
    "b_rvae_shrunk",
    "delta_raw",
    "delta_resid",
    "gate_weight",
    "delta_gated",
    "consistency_score",
    "lcb_match_rvae",
    "positive_match_hit_rate",
    "total_balls",
    "hp_balls",
    "hp_appearances",
    "base_sr_or_econ",
    "hp_sr_or_econ",
    "base_boundary_or_dot_pct",
    "hp_boundary_or_dot_pct",
    "ci90_low",
    "ci90_high",
    "top10_boot_prob",
    "robust_flag",
]


def _plot_wp_calibration(wp_cal: Dict[str, object], chart_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect Calibration")
    for inn, color, label in [(1, "#2563eb", "Innings 1"), (2, "#db2777", "Innings 2")]:
        info = wp_cal[f"innings_{inn}"]
        bins = pd.DataFrame(info["bins"])
        ax.plot(
            bins["mean_pred"],
            bins["mean_actual"],
            marker="o",
            linewidth=2,
            color=color,
            label=f"{label} (Brier={info['brier']:.3f}, AUC={info['roc_auc']:.3f})",
        )
    ax.set_title("5-Fold Grouped CV Win-Probability Calibration")
    ax.set_xlabel("Predicted Win Probability")
    ax.set_ylabel("Observed Win Rate")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(chart_dir / "wp_calibration.png", dpi=200)
    plt.close(fig)


def _plot_regime_divergence(reg_div: Dict[str, object], chart_dir: Path) -> None:
    metrics = reg_div["metrics"]
    labels = ["Run Rate\n(RPO)", "Dot Ball\n(%)", "Boundary\n(%)", "Wicket Rate\n(/100 balls)"]
    keys = ["run_rate", "dot_pct", "boundary_pct", "wicket_rate_per_100"]
    low_vals = [metrics[k]["low"] for k in keys]
    high_vals = [metrics[k]["high"] for k in keys]

    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.6))
    for ax, lbl, lv, hv, k in zip(axes, labels, low_vals, high_vals, keys):
        ax.bar(["Baseline\n(Bottom 75%)", "High Pressure\n(Top 25%)"], [lv, hv], color=["#94a3b8", "#be185d"])
        ax.set_title(f"{lbl}\n(p={metrics[k]['p_value']:.1e})", fontsize=9.5)
        ax.set_ylim(0, max(lv, hv) * 1.16)
        ax.grid(axis="y", alpha=0.25)
        for idx, val in enumerate([lv, hv]):
            ax.text(idx, val * 1.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)
    fig.suptitle("Regime Divergence: Normal Baseline vs. High-Pressure Situations", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(chart_dir / "regime_divergence.png", dpi=200)
    plt.close(fig)


def _plot_shrinkage_diagnostic(bat_tbl: pd.DataFrame, bowl_tbl: pd.DataFrame, chart_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, tbl, title in [
        (axes[0], bat_tbl, "Batters: Raw vs. Shrunk High-Pressure RVAE"),
        (axes[1], bowl_tbl, "Bowlers: Raw vs. Shrunk High-Pressure RVAE"),
    ]:
        top_ids = set(tbl.head(10)["player_id"])
        is_top = tbl["player_id"].isin(top_ids)
        ax.scatter(
            tbl.loc[~is_top, "hp_balls"],
            tbl.loc[~is_top, "p_raw"],
            alpha=0.35,
            s=22,
            color="#94a3b8",
            label="Raw HP RVAE",
        )
        ax.scatter(
            tbl.loc[~is_top, "hp_balls"],
            tbl.loc[~is_top, "p_rvae_shrunk"],
            alpha=0.70,
            s=24,
            color="#2563eb",
            label="Shrunk HP RVAE",
        )
        ax.scatter(
            tbl.loc[is_top, "hp_balls"],
            tbl.loc[is_top, "p_rvae_shrunk"],
            s=55,
            color="#db2777",
            zorder=5,
            label="Top 10",
        )
        ax.axhline(0.0, linestyle="--", color="#475569", linewidth=0.9)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("High-Pressure Balls Sample")
        ax.set_ylabel("HP RVAE per Ball")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(chart_dir / "shrinkage_diagnostic.png", dpi=200)
    plt.close(fig)


def _plot_baseline_vs_pressure(bat_tbl: pd.DataFrame, bowl_tbl: pd.DataFrame, chart_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, tbl, title in [
        (axes[0], bat_tbl, "Batters: Usual Baseline vs. High-Pressure RVAE"),
        (axes[1], bowl_tbl, "Bowlers: Usual Baseline vs. High-Pressure RVAE"),
    ]:
        top_mask = tbl["rank"] <= 10
        ax.scatter(
            tbl.loc[~top_mask, "b_rvae_shrunk"],
            tbl.loc[~top_mask, "p_rvae_shrunk"],
            alpha=0.45,
            s=26,
            color="#64748b",
            label="Eligible Pool",
        )
        ax.scatter(
            tbl.loc[top_mask, "b_rvae_shrunk"],
            tbl.loc[top_mask, "p_rvae_shrunk"],
            s=65,
            color="#db2777",
            zorder=5,
            label="Top 10",
        )
        lims = [
            min(tbl["b_rvae_shrunk"].min(), tbl["p_rvae_shrunk"].min()) - 0.03,
            max(tbl["b_rvae_shrunk"].max(), tbl["p_rvae_shrunk"].max()) + 0.05,
        ]
        span = lims[1] - lims[0]
        ax.plot(lims, lims, "--", color="#334155", linewidth=1.0, label="P = B (No Drop)")
        if "expected_p" in tbl.columns and not tbl.empty:
            ordered_b = tbl.sort_values("b_rvae_shrunk")
            ax.plot(
                ordered_b["b_rvae_shrunk"],
                ordered_b["expected_p"],
                "-",
                color="#2563eb",
                linewidth=1.5,
                label="E[P | B] (Galton Fit)",
            )

        placed_boxes: list[tuple[float, float, float, float]] = []
        box_h = 0.048 * span
        top10_dots = [(float(r["b_rvae_shrunk"]), float(r["p_rvae_shrunk"])) for _, r in tbl.head(10).iterrows()]
        # Sort middle-cluster points gently by rank so #1 gets prime space first
        for _, r in tbl.head(10).iterrows():
            px, py = float(r["b_rvae_shrunk"]), float(r["p_rvae_shrunk"])
            txt = f"{int(r['rank'])}. {r['player_name']}"
            box_w = max(0.22, 0.014 * len(txt)) * span
            dx = 0.025 * span
            dy = 0.045 * span

            chosen = None
            prefer_left_text = px > lims[0] + 0.62 * span
            sides = [("right", -dx), ("left", dx)] if prefer_left_text else [("left", dx), ("right", -dx)]
            for mult in range(0, 6):
                y_steps = [0] if mult == 0 else [mult, -mult]
                for ym in y_steps:
                    for ha_val, x_off in sides:
                        tx, ty = px + x_off, py + ym * dy
                        x0, x1 = (tx, tx + box_w) if ha_val == "left" else (tx - box_w, tx)
                        y0, y1 = ty - 0.35 * box_h, ty + 0.65 * box_h
                        if x0 < lims[0] + 0.01 * span or x1 > lims[1] - 0.01 * span:
                            continue
                        if y0 < lims[0] + 0.01 * span or y1 > lims[1] - 0.02 * span:
                            continue
                        hit_box = any(not (x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1) for bx0, x1_, by0, by1 in [(b[0], b[1], b[2], b[3]) for b in placed_boxes] for bx1 in [x1_])
                        hit_dot = any(x0 <= qx <= x1 and y0 <= qy <= y1 for qx, qy in top10_dots)
                        if not hit_box and not hit_dot:
                            chosen = (tx, ty, ha_val, (x0, x1, y0, y1))
                            break
                    if chosen is not None:
                        break
                if chosen is not None:
                    break

            if chosen is None:
                tx, ty, ha_val = px + (0.015 * span if not prefer_left_text else -0.015 * span), py + 0.01 * span, ("right" if prefer_left_text else "left")
            else:
                tx, ty, ha_val, b_rect = chosen
                placed_boxes.append(b_rect)

            ax.annotate(
                txt,
                xy=(px, py),
                xytext=(tx, ty),
                ha=ha_val,
                va="center",
                fontsize=7.3,
                arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.65, "shrinkA": 2, "shrinkB": 3},
            )
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Shrunk Baseline RVAE / Ball")
        ax.set_ylabel("Shrunk High-Pressure RVAE / Ball")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(chart_dir / "baseline_vs_pressure_scatter.png", dpi=200)
    plt.close(fig)


def _plot_top10_ci(top_tbl: pd.DataFrame, title: str, out_path: Path) -> None:
    ordered = top_tbl.head(10).sort_values("rank", ascending=False)
    y_pos = np.arange(len(ordered))
    labels = [f"#{int(r['rank'])} {r['player_name']} ({r['primary_role']})" for _, r in ordered.iterrows()]
    scores = ordered["composite_score"].to_numpy()
    err_low = np.maximum(scores - ordered["ci90_low"].to_numpy(), 0.0)
    err_high = np.maximum(ordered["ci90_high"].to_numpy() - scores, 0.0)

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.barh(y_pos, scores, color="#be185d", alpha=0.85, height=0.6)
    ax.errorbar(
        scores,
        y_pos,
        xerr=[err_low, err_high],
        fmt="o",
        color="#0f172a",
        capsize=4,
        linewidth=1.3,
        label="Composite Score & 90% Bootstrap CI",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("3-Pillar Reliability Composite Score (z-units)")
    ax.set_title(title, pad=24)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00))
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_sensitivity(sens_df: pd.DataFrame, chart_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, kind, title in [
        (axes[0], "batter", "Batters: Sensitivity vs. Default"),
        (axes[1], "bowler", "Bowlers: Sensitivity vs. Default"),
    ]:
        sub = sens_df.loc[sens_df["kind"] == kind]
        x = np.arange(len(sub))
        w = 0.36
        ax.bar(x - w / 2, sub["top10_jaccard"], width=w, color="#2563eb", label="Top-10 Jaccard")
        ax.bar(x + w / 2, sub["spearman_rho"].fillna(0.0), width=w, color="#db2777", label="Spearman ρ")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["variant"], rotation=20, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.18)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(chart_dir / "sensitivity_summary.png", dpi=200)
    plt.close(fig)


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:.3f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _write_methodology_summary(
    out_dir: Path,
    cfg: PipelineConfig,
    n_matches: int,
    n_ipl: int,
    n_t20i: int,
    n_ties: int,
    n_balls: int,
    val_result: ValuationResult,
    bat_tbl: pd.DataFrame,
    bowl_tbl: pd.DataFrame,
    validation_metrics: Dict[str, object],
    sens_df: pd.DataFrame,
) -> None:
    wp = validation_metrics["wp_calibration"]
    reg = validation_metrics["regime_divergence"]["metrics"]
    sh = validation_metrics["split_half"]
    cs = val_result.cell_size_stats

    view_cols = [
        "rank", "player_name", "teams", "primary_role", "composite_score",
        "p_rvae_shrunk", "b_rvae_shrunk", "delta_raw", "delta_gated",
        "lcb_match_rvae", "positive_match_hit_rate", "total_balls",
        "hp_balls", "hp_appearances", "top10_boot_prob", "robust_flag",
    ]
    bat_view = bat_tbl.head(10)[view_cols]
    bowl_view = bowl_tbl.head(10)[view_cols]

    bat_roles = bat_tbl["primary_role"].value_counts().to_dict()
    bat_top_roles = bat_tbl.head(10)["primary_role"].value_counts().to_dict()
    bowl_roles = bowl_tbl["primary_role"].value_counts().to_dict()
    bowl_top_roles = bowl_tbl.head(10)["primary_role"].value_counts().to_dict()

    md = f"""# SupeRR Selector Season 2 — Round 1 Methodology Summary

**Dataset Processed:** {n_matches} top-tier matches ({n_ipl} IPL at weight {cfg.ipl_weight:.2f}, {n_t20i} Full-Member T20Is at weight {cfg.t20i_weight:.2f}, including {n_ties} tied matches excluded from WP training but scored for pressure), totaling {n_balls:,} deliveries after excluding Associate/'A'-team matches, abandoned/no-result matches, and Super Overs (`innings > 2`).

---

## 1. Pressure Definition
- **Calibrated Hybrid Pressure Index (`PI` ∈ [0, 1]):** Combines out-of-fold ball-level Win-Probability Leverage $E[|\\Delta WP|]$ from 5-fold match-grouped Logistic Regression models (monotonically audited across runs/wickets grids) with 1st-innings crisis parity signals (excess wickets lost vs. par progression + scoring deficit vs. venue/tier par) and a {cfg.knockout_multiplier:.2f}× knockout multiplier.
- **Within-Innings Parity Split:** High-pressure deliveries are the top {100*(1-cfg.high_pressure_quantile):.0f}% of `PI` within each innings; baseline deliveries are the remaining {100*cfg.high_pressure_quantile:.0f}%.
- **Regime Divergence Validation:**
  - Run Rate: Baseline `{reg['run_rate']['low']:.2f}` vs. High-Pressure `{reg['run_rate']['high']:.2f}` RPO (`p={reg['run_rate']['p_value']:.2e}`)
  - Dot %: Baseline `{reg['dot_pct']['low']:.2f}%` vs. High-Pressure `{reg['dot_pct']['high']:.2f}%` (`p={reg['dot_pct']['p_value']:.2e}`)
  - Boundary %: Baseline `{reg['boundary_pct']['low']:.2f}%` vs. High-Pressure `{reg['boundary_pct']['high']:.2f}%` (`p={reg['boundary_pct']['p_value']:.2e}`)
  - Wicket Rate / 100 balls: Baseline `{reg['wicket_rate_per_100']['low']:.2f}` vs. High-Pressure `{reg['wicket_rate_per_100']['high']:.2f}` (`p={reg['wicket_rate_per_100']['p_value']:.2e}`)

---

## 2. Performance Measurement
- **Situation-Conditioned `RVAE`:** Every delivery is compared against hierarchical expectations across `(innings, phase, [pace_or_spin for bowlers], wkt_band, rrr_band, comp_tier, season_band, venue_id)` (total base situation-venue finest cells: `{int(cs['n_finest_cells'])}`, median cell size: `{cs['cell_size_median']:.0f}`, p10: `{cs['cell_size_p10']:.0f}`).
- **State-Dependent Wicket Cost ($V_W$):** Calibrated empirically from unconstrained 1st-innings decisive matches by `(innings, phase, wkt_band)` holding over constant, bounded in `[{cfg.wicket_cost_min}, {cfg.wicket_cost_max}]`.

{_df_to_markdown(val_result.wicket_cost_table[["innings", "phase", "wkt_band", "wicket_cost"]])}

- **3-Pillar Composite:** `{cfg.weight_p_rvae:.2f} * z(P_shrunk) + {cfg.weight_delta:.2f} * z(Delta_gated) + {cfg.weight_consistency:.2f} * z(LCB_shrunk)` where $\\Delta_{{\\text{{resid}}}} = \\hat{{P}}_i - (\\alpha + \\beta \\hat{{B}}_i)$ (Galton baseline-retention residual, $\\beta \\in [0, 1]$) is gated from `0` at pool Q25 baseline to `1` at pool median baseline when positive (and left undamped when negative), and `LCB_shrunk` penalizes match-to-match variance weighted by the Empirical Bayes shrinkage factor.

---

## 3. Fair Comparisons
- **Uniform Eligibility Floors:** ≥{cfg.min_total_balls} total balls (`is_batter_ball` / `is_legal_ball`), ≥{cfg.min_hp_balls} high-pressure balls, and ≥{cfg.min_hp_appearances} pressure appearances (≥{cfg.min_balls_per_appearance} HP balls per match). Qualified pool: **{len(bat_tbl)} batters**, **{len(bowl_tbl)} bowlers**.
- **Empirical Bayes Shrinkage:** Batters `k_B={bat_tbl['k_b_used'].iloc[0]:.1f}`, `k_P={bat_tbl['k_p_used'].iloc[0]:.1f}`; Bowlers `k_B={bowl_tbl['k_b_used'].iloc[0]:.1f}`, `k_P={bowl_tbl['k_p_used'].iloc[0]:.1f}` (shrinking $\\hat{{P}}_i$ toward each player's own shrunk baseline $\\hat{{B}}_i$).
- **Role / Phase Composition:**
  - Batter pool roles: `{bat_roles}` | Top 10 roles: `{bat_top_roles}`
  - Bowler pool roles: `{bowl_roles}` | Top 10 roles: `{bowl_top_roles}`

---

## 4. Evidence for Top 10

### Top 10 Batters Under Pressure
{_df_to_markdown(bat_view)}

### Top 10 Bowlers Under Pressure
{_df_to_markdown(bowl_view)}

---

## 5. Reliability and Limitations
- **WP Calibration (5-fold Match-Grouped CV):**
  - Innings 1: Brier `{wp['innings_1']['brier']:.4f}`, LogLoss `{wp['innings_1']['log_loss']:.4f}`, AUC `{wp['innings_1']['roc_auc']:.4f}`, Max Decile Gap `{wp['innings_1']['max_decile_gap']:.4f}`
  - Innings 2: Brier `{wp['innings_2']['brier']:.4f}`, LogLoss `{wp['innings_2']['log_loss']:.4f}`, AUC `{wp['innings_2']['roc_auc']:.4f}`, Max Decile Gap `{wp['innings_2']['max_decile_gap']:.4f}`
- **Split-Half Reliability (Spearman ρ):**
  - Batters — Temporal (`2022–24` vs `2025–26`, n={sh['batter']['temporal_22_24_vs_25_26']['n_common']}): Composite `ρ={sh['batter']['temporal_22_24_vs_25_26']['spearman_rho']:.3f}` (`p={sh['batter']['temporal_22_24_vs_25_26']['p_value']:.2e}`), Shrunk Pressure RVAE `ρ={sh['batter']['temporal_22_24_vs_25_26']['p_rvae_spearman_rho']:.3f}`; Odd/Even (n={sh['batter']['odd_vs_even_matches']['n_common']}): Composite `ρ={sh['batter']['odd_vs_even_matches']['spearman_rho']:.3f}` (`p={sh['batter']['odd_vs_even_matches']['p_value']:.2e}`), Shrunk Pressure RVAE `ρ={sh['batter']['odd_vs_even_matches']['p_rvae_spearman_rho']:.3f}`
  - Bowlers — Temporal (`2022–24` vs `2025–26`, n={sh['bowler']['temporal_22_24_vs_25_26']['n_common']}): Composite `ρ={sh['bowler']['temporal_22_24_vs_25_26']['spearman_rho']:.3f}` (`p={sh['bowler']['temporal_22_24_vs_25_26']['p_value']:.2e}`), Shrunk Pressure RVAE `ρ={sh['bowler']['temporal_22_24_vs_25_26']['p_rvae_spearman_rho']:.3f}`; Odd/Even (n={sh['bowler']['odd_vs_even_matches']['n_common']}): Composite `ρ={sh['bowler']['odd_vs_even_matches']['spearman_rho']:.3f}` (`p={sh['bowler']['odd_vs_even_matches']['p_value']:.2e}`), Shrunk Pressure RVAE `ρ={sh['bowler']['odd_vs_even_matches']['p_rvae_spearman_rho']:.3f}`
- **Sensitivity Summary:**
{_df_to_markdown(sens_df)}
- **Key Limitations:**
  1. Match-clustered bootstrap resamples at the ranking stage only (WP, pressure, and RVAE models held fixed), slightly understating total end-to-end variance.
  2. Super Overs (`innings > 2`) are excluded from numerical 20-over models.
  3. Fielding quality, dew/toss micro-conditions, and unrecorded boundary dimensions remain unmodeled confounders.
  4. Half-dataset split tests relax eligibility floors (`>=150` total balls, `>=40` HP balls, `>=5` HP appearances), leaving residual wicket/ball-by-ball variance especially in odd/even bowler splits compared with full-pool estimates.
"""
    (out_dir / "methodology_summary.md").write_text(md, encoding="utf-8")


def export_all_artifacts(
    cfg: PipelineConfig,
    matches_clean: pd.DataFrame,
    val_result: ValuationResult,
    bat_tbl: pd.DataFrame,
    bowl_tbl: pd.DataFrame,
    validation_metrics: Dict[str, object],
    boot_bat: pd.DataFrame,
    boot_bowl: pd.DataFrame,
    sens_df: pd.DataFrame,
    robust_ids: Dict[str, set[int]],
) -> None:
    """Write tables, validation JSON/CSVs, matplotlib figures, and methodology summary."""
    out_dir = Path(cfg.output_dir)
    tables_dir = out_dir / "tables"
    val_dir = out_dir / "validation"
    charts_dir = out_dir / "charts"
    for d in (tables_dir, val_dir, charts_dir):
        d.mkdir(parents=True, exist_ok=True)

    for stale_name in (
        "top10_rr_acquirable_batters.csv",
        "top10_rr_acquirable_bowlers.csv",
        "top10_uncapped_batters.csv",
        "top10_uncapped_bowlers.csv",
    ):
        stale_path = tables_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    def _prepare(tbl: pd.DataFrame, boot: pd.DataFrame, kind_key: str) -> pd.DataFrame:
        merged = tbl.merge(boot, on="player_id", how="left")
        merged["robust_flag"] = merged["player_id"].isin(robust_ids[kind_key])
        return merged

    bat_full = _prepare(bat_tbl, boot_bat, "batter")
    bowl_full = _prepare(bowl_tbl, boot_bowl, "bowler")

    bat_full.head(10)[TOP_COLUMNS].to_csv(tables_dir / "top10_batters.csv", index=False)
    bowl_full.head(10)[TOP_COLUMNS].to_csv(tables_dir / "top10_bowlers.csv", index=False)
    bat_full.to_csv(tables_dir / "all_candidates_batters.csv", index=False)
    bowl_full.to_csv(tables_dir / "all_candidates_bowlers.csv", index=False)
    val_result.wicket_cost_table.to_csv(tables_dir / "wicket_cost_table.csv", index=False)

    boot_bat.to_csv(val_dir / "bootstrap_ci_batters.csv", index=False)
    boot_bowl.to_csv(val_dir / "bootstrap_ci_bowlers.csv", index=False)
    sens_df.to_csv(val_dir / "sensitivity.csv", index=False)
    (val_dir / "validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2, default=float), encoding="utf-8"
    )

    _plot_wp_calibration(validation_metrics["wp_calibration"], charts_dir)
    _plot_regime_divergence(validation_metrics["regime_divergence"], charts_dir)
    _plot_shrinkage_diagnostic(bat_full, bowl_full, charts_dir)
    _plot_baseline_vs_pressure(bat_full, bowl_full, charts_dir)
    _plot_top10_ci(bat_full, "Top 10 Batters Under Pressure (90% Bootstrap CI)", charts_dir / "top10_batters_ci.png")
    _plot_top10_ci(bowl_full, "Top 10 Bowlers Under Pressure (90% Bootstrap CI)", charts_dir / "top10_bowlers_ci.png")
    _plot_sensitivity(sens_df, charts_dir)

    n_ipl = int((matches_clean["comp_tier"] == "IPL").sum())
    n_t20i = int((matches_clean["comp_tier"] == "T20I").sum())
    n_ties = int((matches_clean["match_status"] == "tie").sum())
    _write_methodology_summary(
        out_dir=out_dir,
        cfg=cfg,
        n_matches=len(matches_clean),
        n_ipl=n_ipl,
        n_t20i=n_t20i,
        n_ties=n_ties,
        n_balls=len(val_result.deliveries),
        val_result=val_result,
        bat_tbl=bat_full,
        bowl_tbl=bowl_full,
        validation_metrics=validation_metrics,
        sens_df=sens_df,
    )
