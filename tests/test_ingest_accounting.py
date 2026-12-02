"""Tests for Slice 1: ingestion, top-tier filtering, match status, and ball/wicket accounting."""

import pandas as pd
import pytest

from superr_pressure.config import PipelineConfig
from superr_pressure.ingest import classify_matches, load_and_clean_data, process_deliveries


def _base_matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "match_id": 1,
                "comp_id": 100,
                "match_number": 1,
                "match_date": "2024-04-01",
                "stage": "League",
                "venue_id": 10,
                "venue_country": "India",
                "home_team_id": 1,
                "home_team": "Rajasthan Royals",
                "away_team_id": 2,
                "away_team": "Mumbai Indians",
                "home_team_captain_id": 10,
                "away_team_captain_id": 20,
                "toss_win_team_id": 1,
                "toss_opted": "Fielding",
                "man_of_the_match": 10,
                "first_inn_revised_overs": None,
                "second_inn_revised_overs": None,
                "revised_target": None,
                "knock_out": 0,
                "win_team_id": 1,
                "result": "Rajasthan Royals Won by 5 Wickets",
            },
            {
                "match_id": 2,
                "comp_id": 101,
                "match_number": 2,
                "match_date": "2025-02-10",
                "stage": "League",
                "venue_id": 11,
                "venue_country": "India",
                "home_team_id": 3,
                "home_team": "India",
                "away_team_id": 4,
                "away_team": "Australia",
                "home_team_captain_id": 30,
                "away_team_captain_id": 40,
                "toss_win_team_id": 3,
                "toss_opted": "Batting",
                "man_of_the_match": 30,
                "first_inn_revised_overs": None,
                "second_inn_revised_overs": None,
                "revised_target": None,
                "knock_out": 0,
                "win_team_id": 3,
                "result": "India Won Super Over By 10 Runs",
            },
            {
                "match_id": 3,
                "comp_id": 102,
                "match_number": 3,
                "match_date": "2023-09-01",
                "stage": "League",
                "venue_id": 12,
                "venue_country": "UAE",
                "home_team_id": 5,
                "home_team": "India",
                "away_team_id": 6,
                "away_team": "Hong Kong",
                "home_team_captain_id": 30,
                "away_team_captain_id": 60,
                "toss_win_team_id": 5,
                "toss_opted": "Batting",
                "man_of_the_match": 30,
                "first_inn_revised_overs": None,
                "second_inn_revised_overs": None,
                "revised_target": None,
                "knock_out": 0,
                "win_team_id": 5,
                "result": "India Won by 40 Runs",
            },
            {
                "match_id": 4,
                "comp_id": 103,
                "match_number": 4,
                "match_date": "2024-05-15",
                "stage": "League",
                "venue_id": 10,
                "venue_country": "India",
                "home_team_id": 1,
                "home_team": "Rajasthan Royals",
                "away_team_id": 2,
                "away_team": "Mumbai Indians",
                "home_team_captain_id": 10,
                "away_team_captain_id": 20,
                "toss_win_team_id": 1,
                "toss_opted": "Fielding",
                "man_of_the_match": 0,
                "first_inn_revised_overs": None,
                "second_inn_revised_overs": None,
                "revised_target": None,
                "knock_out": 0,
                "win_team_id": None,
                "result": "No Result",
            },
        ]
    )


def test_match_tier_and_status_classification():
    cfg = PipelineConfig()
    m = classify_matches(_base_matches(), cfg)

    # Match 3 (Full vs Associate) excluded; Match 4 (No Result) excluded
    assert set(m["match_id"]) == {1, 2}

    row1 = m.loc[m["match_id"] == 1].iloc[0]
    assert row1["comp_tier"] == "IPL"
    assert row1["comp_weight"] == pytest.approx(1.0)
    assert row1["match_status"] == "decisive"
    assert row1["recency_weight"] == pytest.approx(0.875)

    # Match 2 has "Super Over" without "Tied" -> classified as tie, not decisive
    row2 = m.loc[m["match_id"] == 2].iloc[0]
    assert row2["comp_tier"] == "T20I"
    assert row2["comp_weight"] == pytest.approx(0.85)
    assert row2["match_status"] == "tie"
    assert row2["recency_weight"] == pytest.approx(0.9375)


def test_delivery_accounting_extras_wickets_and_id_collisions():
    cfg = PipelineConfig()
    matches = classify_matches(_base_matches(), cfg)

    # Construct edge-case deliveries in match 1 + Super Over in match 2 + same-name collision
    balls = pd.DataFrame(
        [
            # 1: Wide (1 run) -> not legal ball, not batter ball, bowler pays 1
            {
                "match_id": 1, "innings": 1, "overid": 1, "over_ball_num": 1, "innings_ball_num": 1,
                "batting_team_id": 2, "bowling_team_id": 1,
                "striker_id": 4722, "striker_name": "Rashid Khan",
                "non_striker_id": 999, "non_striker_name": "Partner",
                "bowler_id": 501, "bowler_name": "Bowler A",
                "batting_type": "RHB", "bowling_type": "Right-arm fast", "batting_order": 7,
                "runs": 0, "is_four": False, "is_six": False, "is_wicket": False,
                "dismissal_type_id": None, "dismissal_type": None, "dismissed_player_id": None,
                "extras_type": "wide", "extras1_runs": 1, "extras_2_runs": 0,
            },
            # 2: Overstep no-ball + 4 legbyes in extras_2_runs -> not legal ball, IS batter ball,
            #    team gets 5, bowler pays only extras1_runs=1
            {
                "match_id": 1, "innings": 1, "overid": 1, "over_ball_num": 2, "innings_ball_num": 2,
                "batting_team_id": 2, "bowling_team_id": 1,
                "striker_id": 4722, "striker_name": "Rashid Khan",
                "non_striker_id": 999, "non_striker_name": "Partner",
                "bowler_id": 501, "bowler_name": "Bowler A",
                "batting_type": "RHB", "bowling_type": "Right-arm fast", "batting_order": 7,
                "runs": 0, "is_four": False, "is_six": False, "is_wicket": False,
                "dismissal_type_id": None, "dismissal_type": None, "dismissed_player_id": None,
                "extras_type": "Overstep", "extras1_runs": 1, "extras_2_runs": 4,
            },
            # 3: 'other' no-ball + 2 runs off bat -> not legal ball, IS batter ball, bowler pays 3
            {
                "match_id": 1, "innings": 1, "overid": 1, "over_ball_num": 3, "innings_ball_num": 3,
                "batting_team_id": 2, "bowling_team_id": 1,
                "striker_id": 4722, "striker_name": "Rashid Khan",
                "non_striker_id": 999, "non_striker_name": "Partner",
                "bowler_id": 501, "bowler_name": "Bowler A",
                "batting_type": "RHB", "bowling_type": "Right-arm fast", "batting_order": 7,
                "runs": 2, "is_four": False, "is_six": False, "is_wicket": False,
                "dismissal_type_id": None, "dismissal_type": None, "dismissed_player_id": None,
                "extras_type": "other", "extras1_runs": 1, "extras_2_runs": 0,
            },
            # 4: Penalty 5 runs -> IS legal ball, bowler pays 0
            {
                "match_id": 1, "innings": 1, "overid": 1, "over_ball_num": 4, "innings_ball_num": 4,
                "batting_team_id": 2, "bowling_team_id": 1,
                "striker_id": 4722, "striker_name": "Rashid Khan",
                "non_striker_id": 999, "non_striker_name": "Partner",
                "bowler_id": 501, "bowler_name": "Bowler A",
                "batting_type": "RHB", "bowling_type": "Right-arm fast", "batting_order": 7,
                "runs": 0, "is_four": False, "is_six": False, "is_wicket": False,
                "dismissal_type_id": None, "dismissal_type": None, "dismissed_player_id": None,
                "extras_type": "Penalty", "extras1_runs": 5, "extras_2_runs": 0,
            },
            # 5: Anomalous row: is_wicket=False yet dismissed_player_id populated -> NOT a valid wicket
            {
                "match_id": 1, "innings": 1, "overid": 1, "over_ball_num": 5, "innings_ball_num": 5,
                "batting_team_id": 2, "bowling_team_id": 1,
                "striker_id": 4722, "striker_name": "Rashid Khan",
                "non_striker_id": 999, "non_striker_name": "Partner",
                "bowler_id": 501, "bowler_name": "Bowler A",
                "batting_type": "RHB", "bowling_type": "Right-arm fast", "batting_order": 7,
                "runs": 1, "is_four": False, "is_six": False, "is_wicket": False,
                "dismissal_type_id": None, "dismissal_type": None, "dismissed_player_id": 4722.0,
                "extras_type": None, "extras1_runs": 0, "extras_2_runs": 0,
            },
            # 6: Non-striker RunOut -> valid wicket, NOT bowler_wicket, NOT striker_out, IS nonstriker_out
            {
                "match_id": 1, "innings": 1, "overid": 1, "over_ball_num": 6, "innings_ball_num": 6,
                "batting_team_id": 2, "bowling_team_id": 1,
                "striker_id": 4722, "striker_name": "Rashid Khan",
                "non_striker_id": 999, "non_striker_name": "Partner",
                "bowler_id": 501, "bowler_name": "Bowler A",
                "batting_type": "RHB", "bowling_type": "Right-arm fast", "batting_order": 7,
                "runs": 1, "is_four": False, "is_six": False, "is_wicket": True,
                "dismissal_type_id": 4, "dismissal_type": "RunOut", "dismissed_player_id": 999.0,
                "extras_type": None, "extras1_runs": 0, "extras_2_runs": 0,
            },
            # 7: Obstracting the field (raw typo) -> valid wicket, NOT bowler_wicket
            {
                "match_id": 1, "innings": 1, "overid": 1, "over_ball_num": 7, "innings_ball_num": 7,
                "batting_team_id": 2, "bowling_team_id": 1,
                "striker_id": 20172, "striker_name": "Rashid Khan",
                "non_striker_id": 4722, "non_striker_name": "Rashid Khan",
                "bowler_id": 501, "bowler_name": "Bowler A",
                "batting_type": "RHB", "bowling_type": "Right-arm fast", "batting_order": 8,
                "runs": 0, "is_four": False, "is_six": False, "is_wicket": True,
                "dismissal_type_id": 9, "dismissal_type": "Obstracting the field", "dismissed_player_id": 20172.0,
                "extras_type": None, "extras1_runs": 0, "extras_2_runs": 0,
            },
            # 8: Super Over innings=3 in match 2 -> excluded
            {
                "match_id": 2, "innings": 3, "overid": 1, "over_ball_num": 1, "innings_ball_num": 1,
                "batting_team_id": 3, "bowling_team_id": 4,
                "striker_id": 1001, "striker_name": "Star",
                "non_striker_id": 1002, "non_striker_name": "Star2",
                "bowler_id": 502, "bowler_name": "Bowler B",
                "batting_type": "RHB", "bowling_type": "Right-arm fast", "batting_order": 1,
                "runs": 6, "is_four": False, "is_six": True, "is_wicket": False,
                "dismissal_type_id": None, "dismissal_type": None, "dismissed_player_id": None,
                "extras_type": None, "extras1_runs": 0, "extras_2_runs": 0,
            },
        ]
    )

    clean = process_deliveries(balls, matches)

    # Super over excluded -> 7 rows remain
    assert len(clean) == 7
    assert clean["innings"].max() <= 2

    # Check legal balls: rows 4, 5, 6, 7 -> 4 legal balls
    assert clean["is_legal_ball"].tolist() == [False, False, False, True, True, True, True]
    # Check batter balls: all except wide -> 6 batter balls
    assert clean["is_batter_ball"].tolist() == [False, True, True, True, True, True, True]
    # Team runs: 1, 5, 3, 5, 1, 1, 0
    assert clean["team_runs_ball"].tolist() == [1, 5, 3, 5, 1, 1, 0]
    # Bowler runs conceded: 1, 1, 3, 0, 1, 1, 0
    assert clean["bowler_runs_conceded"].tolist() == [1, 1, 3, 0, 1, 1, 0]
    # Valid wickets: rows 6 and 7 only
    assert clean["is_valid_wicket"].tolist() == [False, False, False, False, False, True, True]
    assert clean["bowler_wicket"].tolist() == [False, False, False, False, False, False, False]
    assert clean["striker_out"].tolist() == [False, False, False, False, False, False, True]
    assert clean["nonstriker_out"].tolist() == [False, False, False, False, False, True, False]

    # Player ID uniqueness preserved across identical names
    assert clean["striker_id"].nunique() == 2
