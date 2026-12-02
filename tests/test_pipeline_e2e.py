"""Tests for Slice 5: validation checks, reporting artifacts, and end-to-end deterministic CLI."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from superr_pressure.cli import run_pipeline
from superr_pressure.config import PipelineConfig
from superr_pressure.reporting import TOP_COLUMNS


def _write_e2e_fixture_csvs(data_dir: Path, n_matches: int = 36) -> None:
    """Create a synthetic Data Pack slice with >=35 eligible batters and bowlers."""
    rng = np.random.default_rng(123)
    matches = []
    balls = []
    mapping = []
    p11 = []

    teams = [
        (1, "Rajasthan Royals"),
        (2, "Mumbai Indians"),
        (3, "India"),
        (4, "Australia"),
    ]
    batters = [(1000 + i, f"Batter_{i}") for i in range(36)]
    bowlers = [(2000 + i, f"Bowler_{i}") for i in range(36)]

    for cid, cname in [(10, "IPL 2024"), (20, "India vs Australia T20I")]:
        t1, t2 = (teams[0], teams[1]) if cid == 10 else (teams[2], teams[3])
        for pid, pname in batters[:18] + bowlers[:18]:
            mapping.append(
                {"comp_id": cid, "comp_name": cname, "team_id": t1[0], "team_name": t1[1], "player_id": pid, "player_name": pname}
            )
        for pid, pname in batters[18:] + bowlers[18:]:
            mapping.append(
                {"comp_id": cid, "comp_name": cname, "team_id": t2[0], "team_name": t2[1], "player_id": pid, "player_name": pname}
            )

    for m_id in range(1, n_matches + 1):
        is_ipl = m_id % 2 == 1
        t1, t2 = (teams[0], teams[1]) if is_ipl else (teams[2], teams[3])
        yr = 2022 + (m_id % 5)
        inn1_strong = m_id % 3 != 0
        inn2_win = not inn1_strong
        win_id = t2[0] if inn2_win else t1[0]
        matches.append(
            {
                "match_id": m_id,
                "comp_id": 10 if is_ipl else 20,
                "match_number": m_id,
                "match_date": f"{yr}-04-{(m_id % 28) + 1:02d}",
                "stage": "Final" if m_id == 1 else "League",
                "venue_id": 50 + (m_id % 3),
                "venue_country": "India",
                "home_team_id": t1[0], "home_team": t1[1],
                "away_team_id": t2[0], "away_team": t2[1],
                "home_team_captain_id": 1000, "away_team_captain_id": 1018,
                "toss_win_team_id": t1[0], "toss_opted": "Batting", "man_of_the_match": 1000,
                "first_inn_revised_overs": np.nan, "second_inn_revised_overs": np.nan,
                "revised_target": np.nan, "knock_out": 1 if m_id == 1 else 0,
                "win_team_id": win_id,
                "result": f"{t2[1] if inn2_win else t1[1]} Won",
            }
        )

        # Rotate subsets of 6 batters & 6 bowlers per match across the 36 players
        for inn in (1, 2):
            bat_pool = batters[:18] if (inn == 1) else batters[18:]
            bowl_pool = bowlers[18:] if (inn == 1) else bowlers[:18]
            strong_bat = (inn == 1 and inn1_strong) or (inn == 2 and inn2_win)
            for b in range(1, 121):
                ov = (b - 1) // 6 + 1
                obn = (b - 1) % 6 + 1
                b_idx = (b + m_id) % 18
                w_idx = (ov + m_id) % 18
                bid, bname = bat_pool[b_idx]
                wid, wname = bowl_pool[w_idx]

                # Give player 1000 & 1018 strong positive scoring, player 2000 & 2018 tight bowling
                is_star_bat = bid in (1000, 1018)
                is_star_bowl = wid in (2000, 2018)
                if is_star_bat:
                    r = int(rng.choice([1, 2, 4, 6], p=[0.35, 0.15, 0.30, 0.20]))
                    w = False
                elif is_star_bowl:
                    r = int(rng.choice([0, 1], p=[0.70, 0.30]))
                    w = bool(rng.random() < 0.10)
                elif strong_bat:
                    r = int(rng.choice([0, 1, 2, 4, 6], p=[0.25, 0.40, 0.12, 0.15, 0.08]))
                    w = bool(rng.random() < 0.03)
                else:
                    r = int(rng.choice([0, 1, 2, 4], p=[0.48, 0.38, 0.08, 0.06]))
                    w = bool(rng.random() < 0.065)

                balls.append(
                    {
                        "match_id": m_id, "innings": inn, "overid": ov,
                        "over_ball_num": obn, "innings_ball_num": b,
                        "batting_team_id": t1[0] if inn == 1 else t2[0],
                        "bowling_team_id": t2[0] if inn == 1 else t1[0],
                        "striker_id": bid, "striker_name": bname,
                        "non_striker_id": bat_pool[(b_idx + 1) % 18][0],
                        "non_striker_name": bat_pool[(b_idx + 1) % 18][1],
                        "bowler_id": wid, "bowler_name": wname,
                        "batting_type": "RHB", "bowling_type": "Right-arm fast",
                        "batting_order": (b_idx % 6) + 1,
                        "runs": r, "is_four": r == 4, "is_six": r == 6, "is_wicket": w,
                        "dismissal_type_id": 1 if w else None,
                        "dismissal_type": "Caught" if w else None,
                        "dismissed_player_id": bid if w else None,
                        "extras_type": None, "extras1_runs": 0, "extras_2_runs": 0,
                        "pace_or_spin": "Pace" if wid % 2 == 0 else "Spin",
                    }
                )

    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(matches).to_csv(data_dir / "matches.csv", index=False)
    pd.DataFrame(balls).to_csv(data_dir / "ball_by_ball.csv", index=False)
    pd.DataFrame(mapping).to_csv(data_dir / "competition_team_player_mapping.csv", index=False)
    pd.DataFrame(
        p11,
        columns=[
            "match_id", "team_id", "player_id", "batting_order",
            "is_played", "is_captain", "is_wk", "is_impact", "is_impact_off",
        ],
    ).to_csv(data_dir / "playing_eleven.csv", index=False)


def test_e2e_pipeline_deterministic_and_writes_all_artifacts(tmp_path: Path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    _write_e2e_fixture_csvs(data_dir, n_matches=50)

    cfg = PipelineConfig(
        data_dir=data_dir,
        output_dir=out_dir,
        min_total_balls=150,
        min_hp_balls=35,
        min_hp_appearances=5,
        min_eligible_pool=20,
        bootstrap_iters=50,
        min_split_rho=-1.0,  # synthetic fixture has random match-to-match splits
    )

    run_pipeline(cfg)

    top_bat = pd.read_csv(out_dir / "tables" / "top10_batters.csv")
    top_bowl = pd.read_csv(out_dir / "tables" / "top10_bowlers.csv")

    assert len(top_bat) == 10
    assert len(top_bowl) == 10
    assert top_bat["rank"].tolist() == list(range(1, 11))
    assert top_bowl["rank"].tolist() == list(range(1, 11))
    assert top_bat["player_id"].nunique() == 10
    assert top_bowl["player_id"].nunique() == 10

    expected_charts = [
        "wp_calibration.png",
        "regime_divergence.png",
        "shrinkage_diagnostic.png",
        "baseline_vs_pressure_scatter.png",
        "top10_batters_ci.png",
        "top10_bowlers_ci.png",
        "sensitivity_summary.png",
    ]
    for cname in expected_charts:
        assert (out_dir / "charts" / cname).is_file()

    assert not (out_dir / "tables" / "top10_rr_acquirable_batters.csv").exists()
    assert not (out_dir / "tables" / "top10_rr_acquirable_bowlers.csv").exists()
    assert not (out_dir / "tables" / "top10_uncapped_batters.csv").exists()
    assert not (out_dir / "tables" / "top10_uncapped_bowlers.csv").exists()

    all_bat_df = pd.read_csv(out_dir / "tables" / "all_candidates_batters.csv")
    all_bowl_df = pd.read_csv(out_dir / "tables" / "all_candidates_bowlers.csv")

    assert list(top_bat.columns) == TOP_COLUMNS
    assert list(top_bowl.columns) == TOP_COLUMNS
    assert len(all_bat_df) == 36
    assert len(all_bowl_df) == 36
    assert 1018 in set(all_bat_df["player_id"])
    assert 1000 in set(top_bat["player_id"])
    assert 1018 in set(top_bat["player_id"])

    md_text = (out_dir / "methodology_summary.md").read_text(encoding="utf-8")
    assert "## 5. Reliability and Limitations" in md_text
    assert "## 6. RR Auction Availability & Exclusion Audit" not in md_text
    metrics = json.loads((out_dir / "validation" / "validation_metrics.json").read_text())
    assert "wp_calibration" in metrics
    assert "regime_divergence" in metrics
    assert "split_half" in metrics
