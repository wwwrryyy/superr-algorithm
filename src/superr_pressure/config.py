"""Central typed configuration for the pressure reliability pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import FrozenSet, Tuple


IPL_TEAMS: FrozenSet[str] = frozenset(
    {
        "Chennai Super Kings",
        "Delhi Capitals",
        "Gujarat Titans",
        "Kolkata Knight Riders",
        "Lucknow Super Giants",
        "Mumbai Indians",
        "Punjab Kings",
        "Rajasthan Royals",
        "Royal Challengers Bengaluru",
        "Sunrisers Hyderabad",
    }
)

FULL_MEMBER_TEAMS: FrozenSet[str] = frozenset(
    {
        "Afghanistan",
        "Australia",
        "Bangladesh",
        "England",
        "India",
        "Ireland",
        "New Zealand",
        "Pakistan",
        "South Africa",
        "Sri Lanka",
        "West Indies",
        "Zimbabwe",
    }
)

BOWLER_WICKET_TYPES: FrozenSet[str] = frozenset(
    {"Caught", "Bowled", "LBW", "Stump", "Hit Wicket"}
)

NON_LEGAL_EXTRAS: FrozenSet[str] = frozenset({"wide", "Overstep", "other"})
BOWLER_PENALTY_EXTRAS: FrozenSet[str] = frozenset({"wide", "Overstep", "other"})


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable hyperparameter and path contract matching PRD.md & ARCHITECTURE.md."""

    data_dir: Path = Path("Data Pack")
    output_dir: Path = Path("outputs")

    # Competition & recency weighting (FR-1)
    ipl_weight: float = 1.00
    t20i_weight: float = 0.85
    include_t20i: bool = True
    year_weights: Tuple[Tuple[int, float], ...] = (
        (2022, 0.75),
        (2023, 0.8125),
        (2024, 0.875),
        (2025, 0.9375),
        (2026, 1.00),
    )

    # WP & Pressure model (FR-3)
    wp_cv_folds: int = 5
    wp_c_reg: float = 0.5
    rrr_cap: float = 36.0
    inn1_leverage_weight: float = 0.35
    inn1_crisis_weight: float = 0.65
    knockout_multiplier: float = 1.15
    high_pressure_quantile: float = 0.75  # Top 25% within each innings
    random_seed: int = 42

    # Context valuation & wicket cost (FR-4)
    venue_shrink_m: float = 300.0
    season_shrink_m: float = 400.0
    tier_shrink_m: float = 500.0
    wicket_cost_min: float = 4.0
    wicket_cost_max: float = 20.0
    wicket_cost_shrink_m: float = 40.0

    # Shrinkage, eligibility & 3-pillar ranking (FR-5)
    shrinkage_scale: float = 1.0
    default_kb_bat: float = 180.0
    default_kp_bat: float = 120.0
    default_kb_bowl: float = 180.0
    default_kp_bowl: float = 120.0
    min_total_balls: int = 300
    min_hp_balls: int = 80
    min_hp_appearances: int = 10
    min_balls_per_appearance: int = 3
    min_eligible_pool: int = 30

    lcb_z: float = 0.84  # ~80th percentile lower confidence bound
    weight_p_rvae: float = 0.65
    weight_delta: float = 0.15
    weight_consistency: float = 0.20

    # Validation thresholds (PRD §4)
    max_brier_inn1: float = 0.24
    max_brier_inn2: float = 0.20
    max_calib_decile_gap: float = 0.08
    min_split_rho: float = 0.30
    bootstrap_iters: int = 1000

    def year_weight_map(self) -> dict[int, float]:
        return dict(self.year_weights)
