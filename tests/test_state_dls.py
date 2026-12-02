"""Tests for Slice 2: pre-ball match state, DLS allotments, phases, and state bands."""

import numpy as np
import pandas as pd
import pytest

from superr_pressure.config import PipelineConfig
from superr_pressure.ingest import classify_matches, process_deliveries
from superr_pressure.state import assign_phase, reconstruct_match_state


def _dls_matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Match 10: Normal 20-over match (120 balls each)
            {
                "match_id": 10, "comp_id": 1, "match_number": 1, "match_date": "2024-04-10",
                "stage": "League", "venue_id": 1, "venue_country": "India",
                "home_team_id": 1, "home_team": "Rajasthan Royals",
                "away_team_id": 2, "away_team": "Mumbai Indians",
                "home_team_captain_id": 1, "away_team_captain_id": 2,
                "toss_win_team_id": 1, "toss_opted": "Batting", "man_of_the_match": 1,
                "first_inn_revised_overs": np.nan, "second_inn_revised_overs": np.nan,
                "revised_target": np.nan, "knock_out": 0, "win_team_id": 1,
                "result": "Rajasthan Royals Won by 10 Runs",
            },
            # Match 11: DLS match like 16753/19959 where only first_inn_revised_overs=66 is set
            {
                "match_id": 11, "comp_id": 2, "match_number": 2, "match_date": "2024-05-10",
                "stage": "League", "venue_id": 2, "venue_country": "India",
                "home_team_id": 3, "home_team": "India",
                "away_team_id": 4, "away_team": "Australia",
                "home_team_captain_id": 3, "away_team_captain_id": 4,
                "toss_win_team_id": 3, "toss_opted": "Batting", "man_of_the_match": 3,
                "first_inn_revised_overs": 66.0, "second_inn_revised_overs": np.nan,
                "revised_target": np.nan, "knock_out": 0, "win_team_id": 3,
                "result": "India Won by 5 Runs",
            },
            # Match 12: DLS shortened 2nd innings with explicit revised_target
            {
                "match_id": 12, "comp_id": 2, "match_number": 3, "match_date": "2025-05-10",
                "stage": "Final", "venue_id": 2, "venue_country": "India",
                "home_team_id": 3, "home_team": "India",
                "away_team_id": 4, "away_team": "Australia",
                "home_team_captain_id": 3, "away_team_captain_id": 4,
                "toss_win_team_id": 3, "toss_opted": "Batting", "man_of_the_match": 4,
                "first_inn_revised_overs": 120.0, "second_inn_revised_overs": 30.0,
                "revised_target": 55.0, "knock_out": 1, "win_team_id": 4,
                "result": "Australia Won by 5 Wickets (DLS)",
            },
        ]
    )


def _ball(match_id, innings, overid, obn, ibn, runs=0, extras_type=None, e1=0, wicket=False, dismissed=None):
    return {
        "match_id": match_id, "innings": innings, "overid": overid,
        "over_ball_num": obn, "innings_ball_num": ibn,
        "batting_team_id": 1 if innings == 1 else 2,
        "bowling_team_id": 2 if innings == 1 else 1,
        "striker_id": 100, "striker_name": "Batter",
        "non_striker_id": 101, "non_striker_name": "Partner",
        "bowler_id": 200, "bowler_name": "Bowler",
        "batting_type": "RHB", "bowling_type": "Right-arm fast", "batting_order": 1,
        "runs": runs, "is_four": runs == 4, "is_six": runs == 6, "is_wicket": wicket,
        "dismissal_type_id": 1 if wicket else None,
        "dismissal_type": "Caught" if wicket else None,
        "dismissed_player_id": dismissed,
        "extras_type": extras_type, "extras1_runs": e1, "extras_2_runs": 0,
    }


def test_phase_boundaries_standard_and_shortened():
    # Standard 20 overs: PP 1-6, MID 7-15, DEATH 16-20
    assert assign_phase(overid=1, allotted_balls=120) == "PP"
    assert assign_phase(overid=6, allotted_balls=120) == "PP"
    assert assign_phase(overid=7, allotted_balls=120) == "MID"
    assert assign_phase(overid=15, allotted_balls=120) == "MID"
    assert assign_phase(overid=16, allotted_balls=120) == "DEATH"
    assert assign_phase(overid=20, allotted_balls=120) == "DEATH"

    # 11-over (66 balls): ceil(0.3*11)=4 -> PP 1..4; last min(5, ceil(0.25*11))=3 -> DEATH 9..11
    assert assign_phase(overid=4, allotted_balls=66) == "PP"
    assert assign_phase(overid=5, allotted_balls=66) == "MID"
    assert assign_phase(overid=8, allotted_balls=66) == "MID"
    assert assign_phase(overid=9, allotted_balls=66) == "DEATH"

    # 5-over (30 balls): ceil(0.3*5)=2 -> PP 1..2; last 2 -> DEATH 4..5
    assert assign_phase(overid=2, allotted_balls=30) == "PP"
    assert assign_phase(overid=3, allotted_balls=30) == "MID"
    assert assign_phase(overid=4, allotted_balls=30) == "DEATH"


def test_preball_shift_dls_inheritance_and_bands():
    cfg = PipelineConfig()
    matches = classify_matches(_dls_matches(), cfg)

    balls = pd.DataFrame(
        [
            # Match 10 Inn 1: 4 runs + wicket, then 6 runs
            _ball(10, 1, 1, 1, 1, runs=4, wicket=True, dismissed=100),
            _ball(10, 1, 1, 2, 2, runs=6),
            # Match 10 Inn 2: wide then normal ball
            _ball(10, 2, 1, 1, 1, runs=0, extras_type="wide", e1=1),
            _ball(10, 2, 1, 2, 2, runs=2),
            # Match 11 Inn 1 (allotted 66): score 10
            _ball(11, 1, 1, 1, 1, runs=6),
            _ball(11, 1, 1, 2, 2, runs=4),
            # Match 11 Inn 2 (second_inn_revised_overs NaN -> inherits 66, target=11)
            _ball(11, 2, 9, 1, 1, runs=1),
            # Match 12 Inn 1: score 100
            _ball(12, 1, 1, 1, 1, runs=4),
            # Match 12 Inn 2 (allotted 30, revised_target=55)
            _ball(12, 2, 4, 1, 1, runs=1),
        ]
    )

    clean = process_deliveries(balls, matches)
    st = reconstruct_match_state(clean)

    # Match 10 Inn 1 ball 1: state BEFORE ball 1 must be 0/0, 120 balls remaining
    m10_i1 = st[(st["match_id"] == 10) & (st["innings"] == 1)]
    assert m10_i1.iloc[0]["team_score_before"] == 0
    assert m10_i1.iloc[0]["wickets_lost_before"] == 0
    assert m10_i1.iloc[0]["legal_balls_before"] == 0
    assert m10_i1.iloc[0]["balls_remaining"] == 120
    assert m10_i1.iloc[0]["rrr_band"] == "INNINGS_1"

    # Match 10 Inn 1 ball 2: state BEFORE ball 2 reflects ball 1 (4/1, 1 legal ball)
    assert m10_i1.iloc[1]["team_score_before"] == 4
    assert m10_i1.iloc[1]["wickets_lost_before"] == 1
    assert m10_i1.iloc[1]["legal_balls_before"] == 1
    assert m10_i1.iloc[1]["balls_remaining"] == 119

    # Match 10 Inn 2 ball 2 (after wide): score=1, legal_balls_before=0, target=11 -> runs_needed=10
    m10_i2 = st[(st["match_id"] == 10) & (st["innings"] == 2)]
    assert m10_i2.iloc[0]["target"] == 11
    assert m10_i2.iloc[1]["team_score_before"] == 1
    assert m10_i2.iloc[1]["legal_balls_before"] == 0
    assert m10_i2.iloc[1]["runs_needed"] == 10
    assert m10_i2.iloc[1]["rrr_band"] == "<8"

    # Match 11 Inn 2 inherits first_inn_revised_overs = 66, target = 10 + 1 = 11
    m11_i2 = st[(st["match_id"] == 11) & (st["innings"] == 2)].iloc[0]
    assert m11_i2["allotted_balls"] == 66
    assert m11_i2["balls_remaining"] == 66
    assert m11_i2["target"] == 11
    assert m11_i2["phase"] == "DEATH"

    # Match 12 Inn 2 uses revised_target=55, allotted=30 -> RRR = 6 * 55 / 30 = 11.0 -> '10-12'
    m12_i2 = st[(st["match_id"] == 12) & (st["innings"] == 2)].iloc[0]
    assert m12_i2["allotted_balls"] == 30
    assert m12_i2["target"] == 55
    assert m12_i2["rrr"] == pytest.approx(11.0)
    assert m12_i2["rrr_band"] == "10-12"
    assert m12_i2["phase"] == "DEATH"
