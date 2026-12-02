"""Tests for Slice 4: situation-conditioned RVAE, wicket cost, shrinkage, gating, and pool guard."""

import numpy as np
import pandas as pd
import pytest

from superr_pressure.config import PipelineConfig
from superr_pressure.ingest import classify_matches, process_deliveries
from superr_pressure.ranking import InsufficientPoolError, rank_players
from superr_pressure.state import reconstruct_match_state
from superr_pressure.valuation import compute_rvae, estimate_wicket_cost


def _build_valuation_fixture(n_matches: int = 24) -> pd.DataFrame:
    """Create deterministic multi-player matches with PP/DEATH wicket-cost contrast and pressure states."""
    rng = np.random.default_rng(7)
    matches = []
    balls = []

    for m_id in range(1, n_matches + 1):
        matches.append(
            {
                "match_id": m_id, "comp_id": 1, "match_number": m_id,
                "match_date": "2025-04-01", "stage": "League",
                "venue_id": 100 + (m_id % 2), "venue_country": "India",
                "home_team_id": 1, "home_team": "Rajasthan Royals",
                "away_team_id": 2, "away_team": "Mumbai Indians",
                "home_team_captain_id": 1, "away_team_captain_id": 2,
                "toss_win_team_id": 1, "toss_opted": "Batting", "man_of_the_match": 1,
                "first_inn_revised_overs": np.nan, "second_inn_revised_overs": np.nan,
                "revised_target": np.nan, "knock_out": 0,
                "win_team_id": 1 if m_id % 2 else 2,
                "result": "Won",
            }
        )
        for inn in (1, 2):
            wkts = 0
            for b in range(1, 121):
                ov = (b - 1) // 6 + 1
                obn = (b - 1) % 6 + 1
                # High scoring when fewer wickets down in PP vs collapsed
                if wkts <= 2:
                    r = int(rng.choice([0, 1, 2, 4, 6], p=[0.28, 0.36, 0.12, 0.16, 0.08]))
                elif wkts <= 5:
                    r = int(rng.choice([0, 1, 2, 4], p=[0.45, 0.38, 0.10, 0.07]))
                else:
                    r = int(rng.choice([0, 1, 2], p=[0.58, 0.34, 0.08]))

                w = bool(wkts < 9 and rng.random() < (0.08 if ov <= 6 and m_id % 3 == 0 else 0.035))
                if w:
                    wkts += 1
                balls.append(
                    {
                        "match_id": m_id, "innings": inn, "overid": ov,
                        "over_ball_num": obn, "innings_ball_num": b,
                        "batting_team_id": 1 if inn == 1 else 2,
                        "bowling_team_id": 2 if inn == 1 else 1,
                        "striker_id": 1000 + (b % 5), "striker_name": f"B{b%5}",
                        "non_striker_id": 1099, "non_striker_name": "Partner",
                        "bowler_id": 2000 + (ov % 5), "bowler_name": f"W{ov%5}",
                        "batting_type": "RHB", "bowling_type": "Right-arm fast", "pace_or_spin": "Pace",
                        "batting_order": 1 + (b % 5),
                        "runs": r, "is_four": r == 4, "is_six": r == 6, "is_wicket": w,
                        "dismissal_type_id": 1 if w else None,
                        "dismissal_type": "Caught" if w else None,
                        "dismissed_player_id": (1000 + (b % 5)) if w else None,
                        "extras_type": None, "extras1_runs": 0, "extras_2_runs": 0,
                    }
                )

    cfg = PipelineConfig()
    m_clean = classify_matches(pd.DataFrame(matches), cfg)
    d_clean = process_deliveries(pd.DataFrame(balls), m_clean)
    return reconstruct_match_state(d_clean)


def test_wicket_cost_state_dependence_and_rvae_conservation():
    cfg = PipelineConfig()
    st = _build_valuation_fixture(30)
    vw_table = estimate_wicket_cost(st, cfg)

    # All V_W bounded within [4, 20]
    assert vw_table["wicket_cost"].between(cfg.wicket_cost_min, cfg.wicket_cost_max).all()

    # Early PP (3-5 wickets down) costs strictly more remaining runs than late DEATH (0-2 down)
    pp_mid = vw_table[(vw_table["innings"] == 1) & (vw_table["phase"] == "PP") & (vw_table["wkt_band"] == "3-5")]["wicket_cost"].iloc[0]
    death_low = vw_table[(vw_table["innings"] == 1) & (vw_table["phase"] == "DEATH") & (vw_table["wkt_band"] == "0-2")]["wicket_cost"].iloc[0]
    assert pp_mid > death_low

    val = compute_rvae(st, cfg)
    # Weighted mean RVAE across all deliveries should be approximately zero (~0)
    bat_df = val.deliveries[val.deliveries["is_batter_ball"]]
    assert abs(bat_df["rvae_bat"].mean()) < 0.05
    assert abs(val.deliveries["rvae_bowl"].mean()) < 0.05


def test_nonstriker_runout_attribution():
    cfg = PipelineConfig()
    st = _build_valuation_fixture(16)
    # Inject a non-striker run-out on ball 1 of match 1 innings 1
    st.loc[0, "is_valid_wicket"] = True
    st.loc[0, "dismissal_type"] = "RunOut"
    st.loc[0, "bowler_wicket"] = False
    st.loc[0, "striker_out"] = False
    st.loc[0, "nonstriker_out"] = True
    st.loc[0, "dismissed_player_id_clean"] = 1099.0

    val = compute_rvae(st, cfg)
    assert val.nonstriker_runout_events["player_id"].tolist() == [1099]
    assert (val.nonstriker_runout_events["rvae_bat_penalty"] <= -cfg.wicket_cost_min).all()


def test_uplift_gating_shrinkage_and_pool_guard():
    # Build synthetic pre-valued deliveries for 35 batters (so pool guard >=30 passes)
    # Player 1: Elite baseline (+0.20), holds under pressure (+0.20) -> delta=0
    # Player 2: Sub-Q25 baseline (-0.25), rises to (-0.05) -> raw delta=+0.20 must be gated to 0!
    # Player 3: High baseline (+0.10), rises strongly under pressure (+0.30) -> full uplift!
    # Player 4: Small HP sample (80 balls) vs Player 3 (240 balls) at identical raw P -> Player 3 shrinks less!
    rows = []
    match_counter = 1
    player_specs = []
    # 31 filler average batters across baseline=0.0, hp=0.0
    for pid in range(100, 131):
        base = -0.20 + 0.013 * (pid - 100)  # spans -0.20 to +0.19
        player_specs.append((pid, base, base, 250, 120))
    player_specs.extend(
        [
            (1, 0.20, 0.20, 250, 150),    # Elite consistent
            (2, -0.30, -0.10, 250, 150),  # Bad-to-mediocre (below Q25 baseline)
            (3, 0.12, 0.30, 250, 200),    # Elite riser (large HP sample)
            (4, 0.12, 0.30, 250, 80),     # Elite riser (smaller HP sample)
        ]
    )

    for pid, b_val, p_val, n_base, n_hp in player_specs:
        # Spread HP across 15 matches (or 10 for pid 4) so appearances >= 10
        n_m = 15 if n_hp >= 120 else 10
        hp_per_m = n_hp // n_m
        base_per_m = n_base // n_m
        for m in range(n_m):
            mid = match_counter
            match_counter += 1
            for _ in range(base_per_m):
                rows.append((mid, pid, b_val, False, 1.0))
            for _ in range(hp_per_m):
                rows.append((mid, pid, p_val, True, 1.0))

    df = pd.DataFrame(rows, columns=["match_id", "striker_id", "rvae_bat", "is_high_pressure", "obs_weight"])
    df["striker_name"] = df["striker_id"].astype(str)
    df["bowler_id"] = 9999
    df["bowler_name"] = "FillerBowl"
    df["rvae_bowl"] = 0.0
    df["is_batter_ball"] = True
    df["is_legal_ball"] = True
    df["batting_order"] = 3
    df["phase"] = "MID"
    df["pace_or_spin"] = "Pace"
    df["batter_runs_ball"] = 1
    df["bowler_runs_conceded"] = 1
    df["is_boundary"] = False
    df["is_dot_batter"] = False
    df["is_dot_bowler"] = False
    df["striker_out"] = False
    df["bowler_wicket"] = False

    p_dir = pd.DataFrame(
        {"player_id": sorted(df["striker_id"].unique()), "player_name": [f"P{i}" for i in sorted(df["striker_id"].unique())], "teams": "IPL"}
    )
    ns_events = pd.DataFrame(columns=["match_id", "player_id", "is_high_pressure", "obs_weight", "rvae_bat_penalty"])

    cfg = PipelineConfig(min_total_balls=300, min_hp_balls=80, min_hp_appearances=10, min_eligible_pool=30)
    bat_tbl = rank_players(df, ns_events, p_dir, kind="batter", cfg=cfg)

    r2 = bat_tbl.loc[bat_tbl["player_id"] == 2].iloc[0]
    r3 = bat_tbl.loc[bat_tbl["player_id"] == 3].iloc[0]
    r4 = bat_tbl.loc[bat_tbl["player_id"] == 4].iloc[0]

    # Player 2 below Q25 baseline gets zero gated uplift credit
    assert r2["gate_weight"] == pytest.approx(0.0)
    assert r2["delta_gated"] == pytest.approx(0.0)

    # Player 3 & 4 both beat Player 2 decisively; Player 3 (larger HP sample) shrinks less than Player 4
    assert r3["p_rvae_shrunk"] > r4["p_rvae_shrunk"]
    assert r3["composite_score"] > r2["composite_score"]

    # Pool guard raises when min_eligible_pool exceeds available players
    strict_cfg = PipelineConfig(min_eligible_pool=100)
    with pytest.raises(InsufficientPoolError):
        rank_players(df, ns_events, p_dir, kind="batter", cfg=strict_cfg)


def test_bowler_pace_spin_context_isolation():
    cfg = PipelineConfig()
    st = _build_valuation_fixture(12)
    # Assign odd overs to high-scoring Pace and even overs to low-scoring Spin in identical situations
    is_spin = (st["overid"] % 2) == 0
    st["pace_or_spin"] = np.where(is_spin, "Spin", "Pace")
    st["bowler_runs_conceded"] = np.where(is_spin, 0.0, 2.0)
    st["bowler_wicket"] = np.where(is_spin, True, False)

    val = compute_rvae(st, cfg)
    d = val.deliveries
    pace_exp = float(d.loc[d["pace_or_spin"] == "Pace", "exp_bowl_runs"].mean())
    spin_exp = float(d.loc[d["pace_or_spin"] == "Spin", "exp_bowl_runs"].mean())
    assert pace_exp > 1.5
    assert spin_exp < 0.5
    assert abs(d.loc[d["pace_or_spin"] == "Pace", "rvae_bowl"].mean()) < 0.05
    assert abs(d.loc[d["pace_or_spin"] == "Spin", "rvae_bowl"].mean()) < 0.05


def test_galton_retention_and_shrunk_lcb_consistency():
    # Verify an elite-baseline player with slight regression to mean still beats a mediocre riser
    # if residual vs E[P|B] is positive, and shrunk LCB reflects match-to-match stability.
    rows = []
    match_counter = 1
    specs = [(100 + i, -0.15 + 0.01 * i, 0.5 * (-0.15 + 0.01 * i), 480, 120, 0.0) for i in range(30)]
    # Elite baseline (B=+0.25) holding strong P=+0.16 when E[P|B=+0.25] ~ +0.125 -> delta_raw < 0 but delta_resid > 0
    specs.append((1, 0.25, 0.16, 480, 120, 0.02))
    # Same P=+0.16, elite B=+0.25, high match-to-match variance -> lower LCB
    specs.append((2, 0.25, 0.16, 480, 120, 0.40))

    for pid, b_val, p_val, n_b, n_p, spread in specs:
        n_m = 12
        for m in range(n_m):
            mid = match_counter
            match_counter += 1
            delta_m = spread if (m % 2 == 0) else -spread
            for _ in range(n_b // n_m):
                rows.append((mid, pid, b_val, False, 1.0))
            for _ in range(n_p // n_m):
                rows.append((mid, pid, p_val + delta_m, True, 1.0))

    df = pd.DataFrame(rows, columns=["match_id", "striker_id", "rvae_bat", "is_high_pressure", "obs_weight"])
    df["striker_name"] = df["striker_id"].astype(str)
    df["bowler_id"] = 9999
    df["bowler_name"] = "FillerBowl"
    df["rvae_bowl"] = 0.0
    df["is_batter_ball"] = True
    df["is_legal_ball"] = True
    df["batting_order"] = 3
    df["phase"] = "MID"
    df["pace_or_spin"] = "Pace"
    df["batter_runs_ball"] = 1
    df["bowler_runs_conceded"] = 1
    df["is_boundary"] = False
    df["is_dot_batter"] = False
    df["is_dot_bowler"] = False
    df["striker_out"] = False
    df["bowler_wicket"] = False

    p_dir = pd.DataFrame(
        {"player_id": sorted(df["striker_id"].unique()), "player_name": [f"P{i}" for i in sorted(df["striker_id"].unique())], "teams": "IPL"}
    )
    ns_events = pd.DataFrame(columns=["match_id", "player_id", "is_high_pressure", "obs_weight", "rvae_bat_penalty"])

    cfg = PipelineConfig(min_total_balls=300, min_hp_balls=80, min_hp_appearances=10, min_eligible_pool=30)
    tbl = rank_players(df, ns_events, p_dir, kind="batter", cfg=cfg)
    r1 = tbl.loc[tbl["player_id"] == 1].iloc[0]
    r2 = tbl.loc[tbl["player_id"] == 2].iloc[0]

    assert r1["delta_raw"] < 0.0
    assert r1["delta_resid"] > 0.0
    assert r1["lcb_match_rvae"] > r2["lcb_match_rvae"]
    assert r1["composite_score"] > r2["composite_score"]


def test_uniform_eligibility_floors_enforced():
    rows = []
    match_counter = 1
    # 30 eligible players (360 total, 120 HP, 12 appearances)
    for i in range(30):
        pid = 100 + i
        for _ in range(12):
            mid = match_counter
            match_counter += 1
            for _ in range(20):
                rows.append((mid, pid, -0.05 + 0.005 * i, False, 1.0))
            for _ in range(10):
                rows.append((mid, pid, -0.02 + 0.006 * i, True, 1.0))

    # Players failing each uniform floor (total < 300, hp < 80, appearances < 10)
    short_specs = [
        (501, 6, 30, 8),    # 228 total, 48 HP, 6 apps -> excluded
        (502, 10, 25, 7),   # 320 total, 70 HP, 10 apps -> excluded
        (503, 9, 25, 10),   # 315 total, 90 HP, 9 apps -> excluded
    ]
    for pid, n_m, n_b, n_p in short_specs:
        for _ in range(n_m):
            mid = match_counter
            match_counter += 1
            for _ in range(n_b):
                rows.append((mid, pid, 0.05, False, 1.0))
            for _ in range(n_p):
                rows.append((mid, pid, 0.25, True, 1.0))

    df = pd.DataFrame(rows, columns=["match_id", "striker_id", "rvae_bat", "is_high_pressure", "obs_weight"])
    df["striker_name"] = df["striker_id"].astype(str)
    df["bowler_id"] = 9999
    df["bowler_name"] = "FillerBowl"
    df["rvae_bowl"] = 0.0
    df["is_batter_ball"] = True
    df["is_legal_ball"] = True
    df["batting_order"] = 4
    df["phase"] = "MID"
    df["pace_or_spin"] = "Pace"
    df["batter_runs_ball"] = 1
    df["bowler_runs_conceded"] = 1
    df["is_boundary"] = False
    df["is_dot_batter"] = False
    df["is_dot_bowler"] = False
    df["striker_out"] = False
    df["bowler_wicket"] = False

    p_dir = pd.DataFrame(
        {"player_id": sorted(df["striker_id"].unique()), "player_name": [f"P{i}" for i in sorted(df["striker_id"].unique())], "teams": "IPL"}
    )
    ns_events = pd.DataFrame(columns=["match_id", "player_id", "is_high_pressure", "obs_weight", "rvae_bat_penalty"])
    cfg = PipelineConfig(
        min_total_balls=300,
        min_hp_balls=80,
        min_hp_appearances=10,
        min_eligible_pool=30,
    )

    tbl = rank_players(df, ns_events, p_dir, kind="batter", cfg=cfg)
    assert len(tbl) == 30
    assert {501, 502, 503}.isdisjoint(set(tbl["player_id"]))
