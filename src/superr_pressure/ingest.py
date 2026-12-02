"""Data ingestion, top-tier filtering, match-status classification, and ball accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd

from .config import (
    BOWLER_PENALTY_EXTRAS,
    BOWLER_WICKET_TYPES,
    FULL_MEMBER_TEAMS,
    IPL_TEAMS,
    NON_LEGAL_EXTRAS,
    PipelineConfig,
)


@dataclass(frozen=True)
class IngestedData:
    """Validated clean tables ready for state reconstruction."""

    matches: pd.DataFrame
    deliveries: pd.DataFrame
    playing_eleven: pd.DataFrame
    player_directory: pd.DataFrame


def _map_recency_weight(years: pd.Series, year_weights: dict[int, float]) -> pd.Series:
    min_year, max_year = min(year_weights), max(year_weights)
    clamped = years.clip(lower=min_year, upper=max_year)
    return clamped.map(year_weights).astype(float)


def classify_matches(matches_df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Filter matches to top-tier competitions and assign status, tier, and recency weights."""
    df = matches_df.copy()

    is_ipl = df["home_team"].isin(IPL_TEAMS) & df["away_team"].isin(IPL_TEAMS)
    is_t20i = (
        df["home_team"].isin(FULL_MEMBER_TEAMS) & df["away_team"].isin(FULL_MEMBER_TEAMS)
        if cfg.include_t20i
        else pd.Series(False, index=df.index)
    )
    df = df.loc[is_ipl | is_t20i].copy()

    df["comp_tier"] = np.where(
        df["home_team"].isin(IPL_TEAMS) & df["away_team"].isin(IPL_TEAMS),
        "IPL",
        "T20I",
    )
    df["comp_weight"] = np.where(df["comp_tier"] == "IPL", cfg.ipl_weight, cfg.t20i_weight)

    result_str = df["result"].fillna("").astype(str)
    is_no_result = result_str.str.contains(r"No Result|Abandoned", case=False, regex=True)
    is_tie = (~is_no_result) & result_str.str.contains(r"Tied|Super Over", case=False, regex=True)
    is_decisive = (~is_no_result) & (~is_tie) & df["win_team_id"].notna()

    df["match_status"] = np.select(
        [is_no_result, is_tie, is_decisive],
        ["no_result", "tie", "decisive"],
        default="unresolved",
    )
    df = df.loc[df["match_status"].isin(["decisive", "tie"])].copy()

    match_dt = pd.to_datetime(df["match_date"])
    df["match_year"] = match_dt.dt.year.astype(int)
    df["season_band"] = np.where(df["match_year"] <= 2023, "2022-2023", "2024-2026")
    df["recency_weight"] = _map_recency_weight(df["match_year"], cfg.year_weight_map())
    df["obs_weight"] = df["comp_weight"] * df["recency_weight"]
    df["knock_out"] = pd.to_numeric(df["knock_out"], errors="coerce").fillna(0).astype(int)
    return df.reset_index(drop=True)


def process_deliveries(balls_df: pd.DataFrame, matches_clean: pd.DataFrame) -> pd.DataFrame:
    """Enforce legal-ball, run, and wicket attribution contracts on delivery rows."""
    valid_match_ids = set(matches_clean["match_id"].tolist())
    df = balls_df.loc[
        balls_df["match_id"].isin(valid_match_ids) & (balls_df["innings"] <= 2)
    ].copy()

    # innings_ball_num is strictly monotonic per (match_id, innings); sort deterministically.
    df = df.sort_values(
        ["match_id", "innings", "innings_ball_num", "overid", "over_ball_num"]
    ).reset_index(drop=True)

    extras_clean = df["extras_type"].fillna("None").astype(str)
    df["extras_clean"] = extras_clean
    df["is_legal_ball"] = ~extras_clean.isin(NON_LEGAL_EXTRAS)
    df["is_batter_ball"] = extras_clean != "wide"

    df["runs"] = pd.to_numeric(df["runs"], errors="coerce").fillna(0).astype(int)
    df["extras1_runs"] = pd.to_numeric(df["extras1_runs"], errors="coerce").fillna(0).astype(int)
    df["extras_2_runs"] = pd.to_numeric(df["extras_2_runs"], errors="coerce").fillna(0).astype(int)

    df["team_runs_ball"] = df["runs"] + df["extras1_runs"] + df["extras_2_runs"]
    df["batter_runs_ball"] = df["runs"]
    df["bowler_runs_conceded"] = df["runs"] + np.where(
        extras_clean.isin(BOWLER_PENALTY_EXTRAS), df["extras1_runs"], 0
    )

    is_wicket_bool = df["is_wicket"].astype(str).str.lower().isin(["true", "1"])
    df["is_valid_wicket"] = is_wicket_bool
    dismissal_str = df["dismissal_type"].fillna("").astype(str)
    df["bowler_wicket"] = is_wicket_bool & dismissal_str.isin(BOWLER_WICKET_TYPES)

    dismissed_id = pd.to_numeric(df["dismissed_player_id"], errors="coerce")
    df["dismissed_player_id_clean"] = dismissed_id
    df["striker_out"] = is_wicket_bool & (dismissed_id == df["striker_id"])
    df["nonstriker_out"] = is_wicket_bool & (dismissed_id == df["non_striker_id"])

    df["is_four_clean"] = df["is_four"].astype(str).str.lower().isin(["true", "1"])
    df["is_six_clean"] = df["is_six"].astype(str).str.lower().isin(["true", "1"])
    df["is_boundary"] = df["is_four_clean"] | df["is_six_clean"]
    df["is_dot_team"] = df["team_runs_ball"] == 0
    df["is_dot_batter"] = df["is_batter_ball"] & (df["batter_runs_ball"] == 0)
    df["is_dot_bowler"] = df["bowler_runs_conceded"] == 0

    match_cols = [
        "match_id",
        "comp_id",
        "match_date",
        "match_year",
        "season_band",
        "stage",
        "venue_id",
        "home_team_id",
        "home_team",
        "away_team_id",
        "away_team",
        "first_inn_revised_overs",
        "second_inn_revised_overs",
        "revised_target",
        "knock_out",
        "win_team_id",
        "comp_tier",
        "comp_weight",
        "recency_weight",
        "obs_weight",
        "match_status",
    ]
    df = df.merge(matches_clean[match_cols], on="match_id", how="inner")

    df["batting_team_won"] = np.where(
        df["match_status"] == "decisive",
        (df["batting_team_id"] == df["win_team_id"]).astype(float),
        np.nan,
    )
    return df


def build_player_directory(
    deliveries: pd.DataFrame, mapping_df: pd.DataFrame, matches_clean: pd.DataFrame
) -> pd.DataFrame:
    """Build unique player_id -> (player_name, teams) lookup across top-tier competitions."""
    valid_comps = set(matches_clean["comp_id"].tolist())
    m_sub = mapping_df.loc[mapping_df["comp_id"].isin(valid_comps)].copy()

    # Fallback names from deliveries in case any player is absent in mapping_df
    bat_names = deliveries[["striker_id", "striker_name"]].rename(
        columns={"striker_id": "player_id", "striker_name": "player_name"}
    )
    bowl_names = deliveries[["bowler_id", "bowler_name"]].rename(
        columns={"bowler_id": "player_id", "bowler_name": "player_name"}
    )
    all_names = (
        pd.concat(
            [m_sub[["player_id", "player_name"]], bat_names, bowl_names],
            ignore_index=True,
        )
        .dropna(subset=["player_id", "player_name"])
        .drop_duplicates(subset=["player_id"], keep="first")
    )

    teams_agg = (
        m_sub.groupby("player_id")["team_name"]
        .apply(lambda s: ", ".join(sorted(set(s.astype(str)))))
        .reset_index()
        .rename(columns={"team_name": "teams"})
    )
    return all_names.merge(teams_agg, on="player_id", how="left").fillna({"teams": ""})


def load_and_clean_data(cfg: PipelineConfig) -> IngestedData:
    """Load CSV files from cfg.data_dir and return validated clean tables."""
    data_dir = cfg.data_dir
    matches_raw = pd.read_csv(data_dir / "matches.csv")
    balls_raw = pd.read_csv(data_dir / "ball_by_ball.csv")
    p11_raw = pd.read_csv(data_dir / "playing_eleven.csv")
    mapping_raw = pd.read_csv(data_dir / "competition_team_player_mapping.csv")

    matches_clean = classify_matches(matches_raw, cfg)
    deliveries_clean = process_deliveries(balls_raw, matches_clean)
    p11_clean = p11_raw.loc[p11_raw["match_id"].isin(set(matches_clean["match_id"]))].copy()
    player_dir = build_player_directory(deliveries_clean, mapping_raw, matches_clean)

    return IngestedData(
        matches=matches_clean,
        deliveries=deliveries_clean,
        playing_eleven=p11_clean,
        player_directory=player_dir,
    )
