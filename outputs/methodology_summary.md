# SupeRR Selector Season 2 — Round 1 Methodology Summary

**Dataset Processed:** 762 top-tier matches (362 IPL at weight 1.00, 400 Full-Member T20Is at weight 0.85, including 7 tied matches excluded from WP training but scored for pressure), totaling 180,524 deliveries after excluding Associate/'A'-team matches, abandoned/no-result matches, and Super Overs (`innings > 2`).

---

## 1. Pressure Definition
- **Calibrated Hybrid Pressure Index (`PI` ∈ [0, 1]):** Combines out-of-fold ball-level Win-Probability Leverage $E[|\Delta WP|]$ from 5-fold match-grouped Logistic Regression models (monotonically audited across runs/wickets grids) with 1st-innings crisis parity signals (excess wickets lost vs. par progression + scoring deficit vs. venue/tier par) and a 1.15× knockout multiplier.
- **Within-Innings Parity Split:** High-pressure deliveries are the top 25% of `PI` within each innings; baseline deliveries are the remaining 75%.
- **Regime Divergence Validation:**
  - Run Rate: Baseline `9.00` vs. High-Pressure `8.87` RPO (`p=9.31e-03`)
  - Dot %: Baseline `34.27%` vs. High-Pressure `31.26%` (`p=0.00e+00`)
  - Boundary %: Baseline `18.84%` vs. High-Pressure `16.77%` (`p=0.00e+00`)
  - Wicket Rate / 100 balls: Baseline `5.13` vs. High-Pressure `6.12` (`p=8.88e-16`)

---

## 2. Performance Measurement
- **Situation-Conditioned `RVAE`:** Every delivery is compared against hierarchical expectations across `(innings, phase, [pace_or_spin for bowlers], wkt_band, rrr_band, comp_tier, season_band, venue_id)` (total base situation-venue finest cells: `3227`, median cell size: `28`, p10: `4`).
- **State-Dependent Wicket Cost ($V_W$):** Calibrated empirically from unconstrained 1st-innings decisive matches by `(innings, phase, wkt_band)` holding over constant, bounded in `[4.0, 20.0]`.

| innings | phase | wkt_band | wicket_cost |
| --- | --- | --- | --- |
| 1 | PP | 0-2 | 12.338 |
| 2 | PP | 0-2 | 12.338 |
| 1 | PP | 3-5 | 11.777 |
| 2 | PP | 3-5 | 11.777 |
| 1 | PP | 6+ | 12.289 |
| 2 | PP | 6+ | 12.289 |
| 1 | MID | 0-2 | 5.457 |
| 2 | MID | 0-2 | 5.457 |
| 1 | MID | 3-5 | 8.939 |
| 2 | MID | 3-5 | 8.939 |
| 1 | MID | 6+ | 10.975 |
| 2 | MID | 6+ | 10.975 |
| 1 | DEATH | 0-2 | 4.000 |
| 2 | DEATH | 0-2 | 4.000 |
| 1 | DEATH | 3-5 | 4.000 |
| 2 | DEATH | 3-5 | 4.000 |
| 1 | DEATH | 6+ | 4.000 |
| 2 | DEATH | 6+ | 4.000 |

- **3-Pillar Composite:** `0.65 * z(P_shrunk) + 0.15 * z(Delta_gated) + 0.20 * z(LCB_shrunk)` where $\Delta_{\text{resid}} = \hat{P}_i - (\alpha + \beta \hat{B}_i)$ (Galton baseline-retention residual, $\beta \in [0, 1]$) is gated from `0` at pool Q25 baseline to `1` at pool median baseline when positive (and left undamped when negative), and `LCB_shrunk` penalizes match-to-match variance weighted by the Empirical Bayes shrinkage factor.

---

## 3. Fair Comparisons
- **Uniform Eligibility Floors:** ≥300 total balls (`is_batter_ball` / `is_legal_ball`), ≥80 high-pressure balls, and ≥10 pressure appearances (≥3 HP balls per match). Qualified pool: **117 batters**, **140 bowlers**.
- **Empirical Bayes Shrinkage:** Batters `k_B=720.0`, `k_P=480.0`; Bowlers `k_B=720.0`, `k_P=480.0` (shrinking $\hat{P}_i$ toward each player's own shrunk baseline $\hat{B}_i$).
- **Role / Phase Composition:**
  - Batter pool roles: `{'MIDDLE': 54, 'TOP': 34, 'FINISHER': 29}` | Top 10 roles: `{'MIDDLE': 5, 'TOP': 4, 'FINISHER': 1}`
  - Bowler pool roles: `{'PP_Pace': 50, 'MID_Spin': 43, 'MID_Pace': 30, 'DEATH_Pace': 15, 'PP_Spin': 2}` | Top 10 roles: `{'MID_Spin': 7, 'PP_Pace': 3}`

---

## 4. Evidence for Top 10

### Top 10 Batters Under Pressure
| rank | player_name | teams | primary_role | composite_score | p_rvae_shrunk | b_rvae_shrunk | delta_raw | delta_gated | lcb_match_rvae | positive_match_hit_rate | total_balls | hp_balls | hp_appearances | top10_boot_prob | robust_flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Suryakumar Yadav | India, Mumbai Indians | MIDDLE | 2.646 | 0.251 | 0.166 | 0.085 | 0.090 | 0.189 | 0.840 | 2707 | 570 | 44 | 0.922 | True |
| 2 | Tim David | Australia, Mumbai Indians, Royal Challengers Bengaluru | FINISHER | 2.168 | 0.207 | 0.126 | 0.080 | 0.081 | 0.143 | 0.712 | 1205 | 540 | 48 | 0.718 | True |
| 3 | Heinrich Klaasen | South Africa, Sunrisers Hyderabad | MIDDLE | 2.006 | 0.197 | 0.151 | 0.046 | 0.050 | 0.150 | 0.791 | 1417 | 402 | 29 | 0.682 | True |
| 4 | Abhishek Sharma | India, Sunrisers Hyderabad | TOP | 1.958 | 0.219 | 0.262 | -0.043 | -0.025 | 0.167 | 0.513 | 2164 | 169 | 20 | 0.655 | True |
| 5 | Shubman Gill | Gujarat Titans, India | TOP | 1.904 | 0.170 | 0.060 | 0.110 | 0.102 | 0.119 | 0.810 | 2658 | 283 | 22 | 0.610 | True |
| 6 | Yashasvi Jaiswal | India, Rajasthan Royals | TOP | 1.827 | 0.158 | 0.045 | 0.113 | 0.103 | 0.124 | 0.795 | 1872 | 201 | 14 | 0.541 | True |
| 7 | Shreyas Iyer | India, Kolkata Knight Riders, Punjab Kings | MIDDLE | 1.680 | 0.156 | 0.063 | 0.093 | 0.085 | 0.094 | 0.775 | 1775 | 456 | 28 | 0.480 | True |
| 8 | Namboori Tilak Varma | India, Mumbai Indians | MIDDLE | 1.482 | 0.148 | 0.097 | 0.052 | 0.049 | 0.088 | 0.635 | 2378 | 758 | 54 | 0.392 | False |
| 9 | Rovman Powell | Delhi Capitals, Kolkata Knight Riders, Rajasthan Royals, West Indies | MIDDLE | 1.453 | 0.134 | 0.055 | 0.080 | 0.071 | 0.088 | 0.812 | 1559 | 570 | 46 | 0.327 | True |
| 10 | Jos Buttler | England, Gujarat Titans, Rajasthan Royals | TOP | 1.440 | 0.147 | 0.111 | 0.035 | 0.034 | 0.097 | 0.671 | 2763 | 325 | 23 | 0.381 | False |

### Top 10 Bowlers Under Pressure
| rank | player_name | teams | primary_role | composite_score | p_rvae_shrunk | b_rvae_shrunk | delta_raw | delta_gated | lcb_match_rvae | positive_match_hit_rate | total_balls | hp_balls | hp_appearances | top10_boot_prob | robust_flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Sunil Narine | Kolkata Knight Riders | MID_Spin | 3.161 | 0.236 | 0.056 | 0.180 | 0.189 | 0.188 | 0.813 | 1506 | 436 | 39 | 0.954 | True |
| 2 | Kuldeep Yadav | Delhi Capitals, India | MID_Spin | 2.257 | 0.174 | -0.011 | 0.186 | 0.128 | 0.113 | 0.610 | 1871 | 617 | 50 | 0.635 | True |
| 3 | Varun Chakravarthy | India, Kolkata Knight Riders | MID_Spin | 1.914 | 0.154 | 0.080 | 0.074 | 0.088 | 0.095 | 0.646 | 2092 | 582 | 51 | 0.521 | True |
| 4 | Jasprit Bumrah | India, Mumbai Indians | PP_Pace | 1.883 | 0.173 | 0.209 | -0.036 | 0.003 | 0.121 | 0.565 | 1690 | 453 | 41 | 0.527 | True |
| 5 | Josh Hazlewood | Australia, Royal Challengers Bengaluru | PP_Pace | 1.843 | 0.159 | 0.141 | 0.019 | 0.044 | 0.101 | 0.566 | 1440 | 400 | 41 | 0.477 | True |
| 6 | Mohammad Nawaz | Pakistan | MID_Spin | 1.816 | 0.141 | 0.046 | 0.095 | 0.102 | 0.080 | 0.646 | 920 | 257 | 25 | 0.428 | False |
| 7 | Abrar Ahmed | Pakistan | MID_Spin | 1.746 | 0.128 | 0.015 | 0.113 | 0.114 | 0.083 | 0.794 | 694 | 227 | 18 | 0.413 | False |
| 8 | Krunal Pandya | Lucknow Super Giants, Royal Challengers Bengaluru | MID_Spin | 1.578 | 0.122 | -0.014 | 0.136 | 0.086 | 0.071 | 0.683 | 1257 | 360 | 29 | 0.330 | False |
| 9 | Shaheen Afridi | Pakistan | PP_Pace | 1.566 | 0.123 | 0.063 | 0.060 | 0.070 | 0.083 | 0.662 | 898 | 226 | 26 | 0.348 | False |
| 10 | Mahedi Hasan | Bangladesh | MID_Spin | 1.488 | 0.129 | 0.123 | 0.005 | 0.028 | 0.083 | 0.488 | 785 | 160 | 18 | 0.330 | False |

---

## 5. Reliability and Limitations
- **WP Calibration (5-fold Match-Grouped CV):**
  - Innings 1: Brier `0.2179`, LogLoss `0.6245`, AUC `0.7045`, Max Decile Gap `0.0501`
  - Innings 2: Brier `0.1236`, LogLoss `0.3839`, AUC `0.9072`, Max Decile Gap `0.0367`
- **Split-Half Reliability (Spearman ρ):**
  - Batters — Temporal (`2022–24` vs `2025–26`, n=63): Composite `ρ=0.312` (`p=1.29e-02`), Shrunk Pressure RVAE `ρ=0.337`; Odd/Even (n=99): Composite `ρ=0.280` (`p=4.95e-03`), Shrunk Pressure RVAE `ρ=0.350`
  - Bowlers — Temporal (`2022–24` vs `2025–26`, n=82): Composite `ρ=0.446` (`p=2.73e-05`), Shrunk Pressure RVAE `ρ=0.445`; Odd/Even (n=121): Composite `ρ=0.217` (`p=1.71e-02`), Shrunk Pressure RVAE `ρ=0.229`
- **Sensitivity Summary:**
| variant | kind | n_eligible | top10_overlap | top10_jaccard | spearman_rho |
| --- | --- | --- | --- | --- | --- |
| hp_top_20pct | batter | 97 | 8 | 0.667 | 0.979 |
| hp_top_20pct | bowler | 121 | 9 | 0.818 | 0.974 |
| hp_top_30pct | batter | 130 | 8 | 0.667 | 0.975 |
| hp_top_30pct | bowler | 153 | 7 | 0.538 | 0.980 |
| shrink_0.5x | batter | 117 | 8 | 0.667 | 0.973 |
| shrink_0.5x | bowler | 140 | 8 | 0.667 | 0.974 |
| shrink_2.0x | batter | 117 | 10 | 1.000 | 0.962 |
| shrink_2.0x | bowler | 140 | 7 | 0.538 | 0.964 |
| ipl_only | batter | 94 | 7 | 0.538 | 0.867 |
| ipl_only | bowler | 112 | 5 | 0.333 | 0.886 |
- **Key Limitations:**
  1. Match-clustered bootstrap resamples at the ranking stage only (WP, pressure, and RVAE models held fixed), slightly understating total end-to-end variance.
  2. Super Overs (`innings > 2`) are excluded from numerical 20-over models.
  3. Fielding quality, dew/toss micro-conditions, and unrecorded boundary dimensions remain unmodeled confounders.
  4. Half-dataset split tests relax eligibility floors (`>=150` total balls, `>=40` HP balls, `>=5` HP appearances), leaving residual wicket/ball-by-ball variance especially in odd/even bowler splits compared with full-pool estimates.
