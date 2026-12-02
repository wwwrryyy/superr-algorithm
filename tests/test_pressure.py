"""Tests for Slice 3: WP cross-validation, monotonicity audit, leverage, and regime parity."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from superr_pressure.config import PipelineConfig
from superr_pressure.ingest import classify_matches, process_deliveries
from superr_pressure.pressure import (
    MonotonicityViolationError,
    WinProbModelBundle,
    check_wp_monotonicity,
    compute_pressure_index,
)
from superr_pressure.state import reconstruct_match_state


def _synthetic_matches_and_balls(n_matches: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic multi-match synthetic T20 data where stronger early/chase states win."""
    rng = np.random.default_rng(42)
    matches = []
    balls = []

    for m_idx in range(1, n_matches + 1):
        # Last match is a tie (Super Over), rest decisive
        is_tie = m_idx == n_matches
        inn1_target_strength = 180 if m_idx % 2 == 1 else 145
        inn2_chased = (m_idx % 2 == 0) if not is_tie else False

        win_id = 2 if inn2_chased else 1
        if is_tie:
            result = "Team A Tied with Team B (Team A won the Super Over)"
        elif inn2_chased:
            result = "Mumbai Indians Won by 4 Wickets"
        else:
            result = "Rajasthan Royals Won by 15 Runs"

        matches.append(
            {
                "match_id": m_idx, "comp_id": 1, "match_number": m_idx,
                "match_date": f"2024-04-{m_idx:02d}", "stage": "Final" if m_idx == 1 else "League",
                "venue_id": 10, "venue_country": "India",
                "home_team_id": 1, "home_team": "Rajasthan Royals",
                "away_team_id": 2, "away_team": "Mumbai Indians",
                "home_team_captain_id": 10, "away_team_captain_id": 20,
                "toss_win_team_id": 1, "toss_opted": "Batting", "man_of_the_match": 10,
                "first_inn_revised_overs": np.nan, "second_inn_revised_overs": np.nan,
                "revised_target": np.nan, "knock_out": 1 if m_idx == 1 else 0,
                "win_team_id": win_id, "result": result,
            }
        )

        # Innings 1: 120 balls across 20 overs
        inn1_runs_total = 0
        for b_num in range(1, 121):
            ov = (b_num - 1) // 6 + 1
            obn = (b_num - 1) % 6 + 1
            if inn1_target_strength >= 180:
                r = int(rng.choice([0, 1, 2, 4, 6], p=[0.25, 0.40, 0.12, 0.15, 0.08]))
                w = bool(rng.random() < 0.035)
            else:
                r = int(rng.choice([0, 1, 2, 4], p=[0.42, 0.40, 0.10, 0.08]))
                w = bool(rng.random() < 0.075)
            inn1_runs_total += r
            balls.append(
                {
                    "match_id": m_idx, "innings": 1, "overid": ov,
                    "over_ball_num": obn, "innings_ball_num": b_num,
                    "batting_team_id": 1, "bowling_team_id": 2,
                    "striker_id": 100 + (b_num % 4), "striker_name": f"Bat{b_num%4}",
                    "non_striker_id": 110, "non_striker_name": "Partner",
                    "bowler_id": 200 + (ov % 4), "bowler_name": f"Bowl{ov%4}",
                    "batting_type": "RHB", "bowling_type": "Right-arm fast", "batting_order": 1,
                    "runs": r, "is_four": r == 4, "is_six": r == 6, "is_wicket": w,
                    "dismissal_type_id": 1 if w else None,
                    "dismissal_type": "Caught" if w else None,
                    "dismissed_player_id": (100 + (b_num % 4)) if w else None,
                    "extras_type": None, "extras1_runs": 0, "extras_2_runs": 0,
                }
            )

        # Innings 2: 120 balls
        for b_num in range(1, 121):
            ov = (b_num - 1) // 6 + 1
            obn = (b_num - 1) % 6 + 1
            if inn2_chased:
                r = int(rng.choice([0, 1, 2, 4, 6], p=[0.22, 0.40, 0.13, 0.16, 0.09]))
                w = bool(rng.random() < 0.03)
            else:
                r = int(rng.choice([0, 1, 2, 4], p=[0.46, 0.38, 0.10, 0.06]))
                w = bool(rng.random() < 0.07)
            balls.append(
                {
                    "match_id": m_idx, "innings": 2, "overid": ov,
                    "over_ball_num": obn, "innings_ball_num": b_num,
                    "batting_team_id": 2, "bowling_team_id": 1,
                    "striker_id": 300 + (b_num % 4), "striker_name": f"ChaseBat{b_num%4}",
                    "non_striker_id": 310, "non_striker_name": "ChasePartner",
                    "bowler_id": 400 + (ov % 4), "bowler_name": f"DefBowl{ov%4}",
                    "batting_type": "LHB", "bowling_type": "Left-arm fast", "batting_order": 1,
                    "runs": r, "is_four": r == 4, "is_six": r == 6, "is_wicket": w,
                    "dismissal_type_id": 1 if w else None,
                    "dismissal_type": "Caught" if w else None,
                    "dismissed_player_id": (300 + (b_num % 4)) if w else None,
                    "extras_type": None, "extras1_runs": 0, "extras_2_runs": 0,
                }
            )

    return pd.DataFrame(matches), pd.DataFrame(balls)


def test_monotonicity_audit_catches_inverted_model():
    # Build a synthetic LR with inverted coefficients (runs_needed positive -> WP rises!)
    scaler = StandardScaler()
    scaler.fit(np.zeros((10, 5)))
    lr = LogisticRegression()
    lr.classes_ = np.array([0.0, 1.0])
    # Features: [log_runs_needed, frac_remaining, wickets_in_hand, rrr_capped, rrr_diff_par]
    lr.coef_ = np.array([[2.0, 0.5, -1.0, 0.5, 0.5]])
    lr.intercept_ = np.array([0.0])

    # Also build valid inn1 dummy
    lr1 = LogisticRegression()
    lr1.classes_ = np.array([0.0, 1.0])
    lr1.coef_ = np.array([[1.0, -1.0, -0.5, 0.1]])
    lr1.intercept_ = np.array([0.0])

    bundle = WinProbModelBundle(
        inn1_models=[(StandardScaler().fit(np.zeros((10, 4))), lr1)],
        inn2_models=[(scaler, lr)],
        par_rpo_global=8.0,
    )
    with pytest.raises(MonotonicityViolationError):
        check_wp_monotonicity(bundle)


def test_pressure_pipeline_cv_tie_scoring_garbage_time_and_parity():
    cfg = PipelineConfig(wp_cv_folds=4)
    m_raw, b_raw = _synthetic_matches_and_balls(12)
    matches = classify_matches(m_raw, cfg)
    clean = process_deliveries(b_raw, matches)
    st = reconstruct_match_state(clean)

    result = compute_pressure_index(st, cfg)
    df = result.deliveries

    # 1. Exact 25% high-pressure parity within each innings
    for inn in (1, 2):
        sub = df[df["innings"] == inn]
        hp_frac = sub["is_high_pressure"].mean()
        assert hp_frac == pytest.approx(0.25, abs=0.015)

    # 2. Tie match (match_id=12) was scored by fold-mean (no NaN WP or pressure_index)
    tie_rows = df[df["match_id"] == 12]
    assert len(tie_rows) == 240
    assert tie_rows["wp_pred"].notna().all()
    assert tie_rows["pressure_index"].between(0.0, 1.0).all()

    # 3. WP model passed monotonicity audit and garbage-time chase (need 45 off 6) has
    #    strictly lower leverage than tight chase (need 12 off 6) at identical wickets
    tight_lev = result.evaluate_state_leverage(
        innings=2, balls_remaining=6, allotted_balls=120,
        wickets_lost_before=4, runs_needed=12.0, score_vs_par=0.0,
        par_rpo=8.0, phase="DEATH",
    )
    garbage_lev = result.evaluate_state_leverage(
        innings=2, balls_remaining=6, allotted_balls=120,
        wickets_lost_before=4, runs_needed=45.0, score_vs_par=0.0,
        par_rpo=8.0, phase="DEATH",
    )
    assert tight_lev > garbage_lev * 2.0
