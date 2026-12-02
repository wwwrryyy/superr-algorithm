"""Pre-ball match state reconstruction, DLS ball allotments, phases, and context bands."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def assign_phase(overid: int, allotted_balls: int) -> str:
    """Assign T20 phase ('PP', 'MID', 'DEATH') accounting for shortened DLS innings."""
    allotted_overs = max(1, math.ceil(allotted_balls / 6.0))
    pp_end = math.ceil(0.3 * allotted_overs)
    death_len = min(5, math.ceil(0.25 * allotted_overs))
    if overid <= pp_end:
        return "PP"
    if overid > allotted_overs - death_len:
        return "DEATH"
    return "MID"


def _assign_phase_vectorized(overid: pd.Series, allotted_balls: pd.Series) -> np.ndarray:
    allotted_overs = np.maximum(1, np.ceil(allotted_balls.to_numpy(dtype=float) / 6.0))
    pp_end = np.ceil(0.3 * allotted_overs)
    death_len = np.minimum(5.0, np.ceil(0.25 * allotted_overs))
    ov = overid.to_numpy(dtype=float)
    return np.where(ov <= pp_end, "PP", np.where(ov > allotted_overs - death_len, "DEATH", "MID"))


def reconstruct_match_state(deliveries: pd.DataFrame) -> pd.DataFrame:
    """Compute pre-ball cumulative scores, wickets, DLS allotments, targets, and phases."""
    df = deliveries.sort_values(
        ["match_id", "innings", "innings_ball_num", "overid", "over_ball_num"]
    ).reset_index(drop=True)

    grp = df.groupby(["match_id", "innings"], sort=False)

    # Strictly pre-ball cumulative state: cumsum() minus current row
    df["legal_balls_before"] = grp["is_legal_ball"].cumsum().astype(int) - df["is_legal_ball"].astype(int)
    raw_wkts_before = grp["is_valid_wicket"].cumsum().astype(int) - df["is_valid_wicket"].astype(int)
    df["wickets_lost_before"] = raw_wkts_before.clip(lower=0, upper=9)
    df["wickets_in_hand"] = 10 - df["wickets_lost_before"]
    df["team_score_before"] = grp["team_runs_ball"].cumsum().astype(int) - df["team_runs_ball"].astype(int)

    # Total & remaining innings runs (used later for empirical wicket cost V_W)
    df["innings_final_score"] = grp["team_runs_ball"].transform("sum").astype(int)
    df["remaining_innings_runs"] = (df["innings_final_score"] - df["team_score_before"]).astype(int)

    # DLS allotted balls: columns store legal balls directly; inn 2 falls back to inn 1 then 120
    first_rev = pd.to_numeric(df["first_inn_revised_overs"], errors="coerce")
    second_rev = pd.to_numeric(df["second_inn_revised_overs"], errors="coerce")
    inn1_allotted = first_rev.fillna(120.0)
    inn2_allotted = second_rev.fillna(first_rev).fillna(120.0)
    df["allotted_balls"] = np.where(df["innings"] == 1, inn1_allotted, inn2_allotted).astype(int)

    df["balls_remaining"] = np.maximum(df["allotted_balls"] - df["legal_balls_before"], 1).astype(int)
    df["frac_remaining"] = df["balls_remaining"] / np.maximum(df["allotted_balls"], 1)

    # 1st-innings final total per match for chase target
    inn1_totals = (
        df.loc[df["innings"] == 1, ["match_id", "innings_final_score"]]
        .drop_duplicates("match_id")
        .rename(columns={"innings_final_score": "_inn1_total"})
    )
    df = df.merge(inn1_totals, on="match_id", how="left")

    rev_target = pd.to_numeric(df["revised_target"], errors="coerce")
    computed_target = rev_target.fillna(df["_inn1_total"] + 1.0)
    df["target"] = np.where(df["innings"] == 2, computed_target, np.nan)
    df = df.drop(columns=["_inn1_total"])

    df["runs_needed"] = np.where(
        df["innings"] == 2,
        np.maximum(df["target"] - df["team_score_before"], 1.0),
        np.nan,
    )

    df["crr"] = np.where(
        df["legal_balls_before"] > 0,
        6.0 * df["team_score_before"] / np.maximum(df["legal_balls_before"], 1),
        0.0,
    )
    df["rrr"] = np.where(
        df["innings"] == 2,
        6.0 * df["runs_needed"] / np.maximum(df["balls_remaining"], 1),
        np.nan,
    )

    df["phase"] = _assign_phase_vectorized(df["overid"], df["allotted_balls"])

    wb = df["wickets_lost_before"].to_numpy()
    df["wkt_band"] = np.where(wb <= 2, "0-2", np.where(wb <= 5, "3-5", "6+"))

    rrr_vals = df["rrr"].to_numpy(dtype=float)
    inn_vals = df["innings"].to_numpy()
    df["rrr_band"] = np.where(
        inn_vals == 1,
        "INNINGS_1",
        np.where(
            rrr_vals < 8.0,
            "<8",
            np.where(rrr_vals < 10.0, "8-10", np.where(rrr_vals <= 12.0, "10-12", ">12")),
        ),
    )

    return df
