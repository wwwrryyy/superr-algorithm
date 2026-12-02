# Product Requirements Document (PRD): SupeRR Selector Season 2 — Round 1 Pressure Reliability Engine

## 1. Objective & Scope
Build a transparent, reproducible, data-driven algorithm to solve **Round 1 of Rajasthan Royals' SupeRR Selector Season 2**:
> *Identify and rank the 10 most reliable batters and 10 most reliable bowlers under high-pressure T20 match situations compared with their usual performance levels.*

### Deliverables
1. **Top 10 Batters Under Pressure** (Rank 1–10, unique players).
2. **Top 10 Bowlers Under Pressure** (Rank 1–10, unique players).
3. **Methodology & Evidence Package:** Reproducible tables, validation diagnostics, and publication-ready charts supporting the [Round 1 Problem Statement](file:///Users/shawnsc/Projects/rajasthan-algo/Data%20Pack/Round%201%20Problem%20Statement%20_%20SupeRR%20Selector%20Season%202.docx.pdf).

### Explicit Non-Goals (Round 1)
- IPL auction price estimation, purse optimization, or squad-slot allocation.
- Rankings based on reputation, career totals prior to 2022, or Associate / `'A'`-team stat-padding.

---

## 2. Dataset Inventory & Verified Data Contracts

All inputs reside in [Data Pack](file:///Users/shawnsc/Projects/rajasthan-algo/Data%20Pack):

| File | Rows | Role in Pipeline | Key Verified Quirks / Guards |
|---|---:|---|---|
| [ball_by_ball.csv](file:///Users/shawnsc/Projects/rajasthan-algo/Data%20Pack/ball_by_ball.csv) | 200,999 | Delivery-level events (`2022-01-22` to `2026-11-01`) | `over_ball_num` & `innings_ball_num` increment on wides/no-balls (`innings_ball_num` is strictly monotonic per innings — safe sort key); `bowl_speed` missing/0 on ~77.9k balls; 4 overs with ≠6 legal balls (scorer errors, tolerated); 1 row (`match_id 17555`) has `extras_2_runs = 1` on a non-extra ball |
| [matches.csv](file:///Users/shawnsc/Projects/rajasthan-algo/Data%20Pack/matches.csv) | 883 | Match metadata, venues, stages, DLS, results | `*_revised_overs` store **allotted legal balls** (e.g., `114.0`, `90.0`), not overs; `second_inn_revised_overs` can be null even when innings 2 was shortened (`16753`, `19959`); 41 rows have null `win_team_id`; Super-Over-decided ties carry the Super Over winner in `win_team_id` |
| [competitions.csv](file:///Users/shawnsc/Projects/rajasthan-algo/Data%20Pack/competitions.csv) | 141 | Tournament/series format (`134` T20I, `7` T20) | Includes IPL `2022`–`2026` + 2 Emerging/Rising Stars comps |
| [teams.csv](file:///Users/shawnsc/Projects/rajasthan-algo/Data%20Pack/teams.csv) | 353 | Comp-to-team mapping (`38` unique teams) | 10 IPL franchises, 12 Full-Member nations, 11 Associates, 5 `'A'` teams |
| [playing_eleven.csv](file:///Users/shawnsc/Projects/rajasthan-algo/Data%20Pack/playing_eleven.csv) | 28,381 | Match XIs, `is_impact`, `is_impact_off`, `is_wk`, `is_captain` | `batting_order` null for 8,678 non-batting/bench rows |
| [competition_team_player_mapping.csv](file:///Users/shawnsc/Projects/rajasthan-algo/Data%20Pack/competition_team_player_mapping.csv) | 6,413 | Squad mappings per comp | **7 `player_name` collisions** across distinct `player_id`s (e.g., `Rashid Khan` `4722` vs Nepal `20172`; `Abdul Samad` `7446` vs `6922`) |

### Mandatory Data Integrity Rules
- **Unique Identity:** Group and rank strictly by `player_id` (`striker_id`, `bowler_id`, `dismissed_player_id`), never `player_name`.
- **Legal Ball & Run Attribution** (verified: all but 4 overs contain exactly 6 legal balls under these rules):
  - `is_legal_ball`: `extras_type` not in `{'wide', 'Overstep', 'other'}` (`Penalty` is a legal ball; `other` is a non-overstep no-ball).
  - `is_batter_ball`: `extras_type != 'wide'`.
  - `team_runs_ball = runs + extras1_runs + extras_2_runs`.
  - `batter_runs_ball = runs`.
  - `bowler_runs_conceded = runs + (extras1_runs if extras_type in {'wide', 'Overstep', 'other'} else 0)` (byes, legbyes, `extras_2_runs` on no-balls, and `Penalty` are excluded).
- **Wicket Attribution:**
  - Only count dismissals where `is_wicket == True` (excludes 12 non-wicket rows where `dismissed_player_id` is non-null).
  - Batter dismissal is charged to `dismissed_player_id` (protects strikers on non-striker run-outs).
  - Bowler wicket credit requires `dismissal_type` in `{'Caught', 'Bowled', 'LBW', 'Stump', 'Hit Wicket'}`.

---

## 3. Functional Requirements

### FR-1: Competition Filtering & Weighting
- **Strict Top-Tier Scope (`799` matches):**
  - **IPL (`371` matches):** Both teams IPL franchises (`weight = 1.00`).
  - **Full-Member T20Is (`428` matches):** Both teams ICC Full Members (`weight = 0.85`).
- **Exclusions (`84` matches):** All `45` Associate-only / `'A'`-team matches and `39` Full-vs-Associate matches.
- **Recency Decay:** Linear by match year (`2022: 0.75`, `2023: 0.8125`, `2024: 0.875`, `2025: 0.9375`, `2026: 1.00`).

### FR-2: Edge-Case Policy

| Case | Top-tier count | WP model training | Pressure scoring & rankings |
|---|---:|---|---|
| Decisive 20-over result | 755 | ✅ Include | ✅ Include |
| Tied after 20 overs (`result` matches `Tied\|Super Over`: `18532`, `21176`, `28962`, `34429`, `40725`, `45512`, `50359`) | 7 | ❌ Exclude (20-over regulation ended tied; Super Over winner is a coin-flip label) | ✅ Include (maximum-pressure finishes) |
| `No Result` / `Match Abandoned` | 37 | ❌ Exclude | ❌ Exclude |
| DLS / revised overs (subset of above) | 33 | ✅ Include if decisive (using revised allotments & targets) | ✅ Include if not `No Result`/`Abandoned` |
| Super Over deliveries (`innings` 3–4) | 4 matches | ❌ Exclude | ❌ Exclude numerically (qualitative note only) |

- **DLS Allotment Rule:** Innings 1 allotted balls = `first_inn_revised_overs` else `120`. Innings 2 allotted balls = `second_inn_revised_overs`, else `first_inn_revised_overs`, else `120` (fixes `16753` and `19959`, whose 2nd innings were 66 balls with a null 2nd-innings field). Chase target = `revised_target` else `innings_1_score + 1`.
- **Scoring Unseen Matches:** Matches excluded from WP training (ties) are scored with the mean prediction of the 5 fold models.

### FR-3: Calibrated Hybrid Pressure Index (`PI`)
Each delivery receives a continuous `pressure_index` $\in [0, 1]$ computed from **pre-ball state only**:
1. **Win-Probability Model (`WP`):** L2-regularized Logistic Regression per innings, trained with **5-fold `match_id`-grouped CV** on decisive matches, using smooth bounded features (e.g., `log1p(runs_needed)`, `balls_remaining / allotted_balls`, capped `rrr`). Out-of-fold predictions are used for every training-match delivery. Monotonicity is **audited, not guaranteed**: a grid check asserting WP falls as `runs_needed` / `wickets_lost` rise must pass or the pipeline fails.
2. **Ball-Level Leverage:** Expected absolute WP swing $E[|\Delta WP|]$ across counterfactual outcomes {wicket, 0, 1, 2, 4, 6, wide}, weighted by empirical phase outcome frequencies — suppressing garbage time.
3. **1st-Innings Stress Parity:** Blend leverage with 1st-innings crisis indicators (wickets lost vs. expected at that ball, scoring deficit vs. venue/phase par).
4. **Knockout Bonus:** Bounded `1.15×` multiplier for `knock_out == 1`, applied **before** percentile thresholding, clipped at `1.0`.
5. **Regime Split (explicit design choice):** Percentile ranks are computed **within each innings**, so each innings contributes exactly 25% of high-pressure balls. This enforces 1st/2nd-innings parity by construction and is documented as a deliberate choice.
   - **High-Pressure ($P_i$):** top `25%` of `pressure_index` within innings.
   - **Baseline ($B_i$):** remaining `75%`.

### FR-4: Context-Adjusted Execution Metric (`RVAE`)
Execution quality is measured **against the average performance in the same situation**, separately from pressure weight:
- **Context:** $c = (\text{comp\_tier}, \text{season\_band}, \text{venue}, \text{innings}, \text{phase}, [\text{pace\_or\_spin for bowlers}], \text{wkt\_band}, \text{rrr\_band})$, where `wkt_band` = wickets-lost band (`0–2`, `3–5`, `6+`), `rrr_band` = required-rate band (`<8`, `8–10`, `10–12`, `>12` in Innings 2; literal `"INNINGS_1"` in Innings 1 so `groupby` never drops nulls), and bowler expectations root-condition on `pace_or_spin` (Pace vs. Spin, root-smoothed before `(innings, phase, wkt_band)` so rare cells do not leak across bowling types). Low-sample cells shrink hierarchically toward coarser cells.
- **Phase definition (incl. shortened innings):** with `A` = allotted overs, Powerplay = overs `1..ceil(0.3·A)`; Death = last `min(5, ceil(0.25·A))` overs; Middle = the rest. For `A = 20`: PP 1–6, MID 7–15, DEATH 16–20.
- **State-Dependent Wicket Cost $V_W(\text{innings}, \text{phase}, \text{wkt\_band})$:** empirical marginal drop in remaining-innings runs per extra wicket estimated from unconstrained 1st-innings decisive matches (avoiding 2nd-innings chase-target censoring), bounded `[4, 20]` runs.
- **Batter Delivery Value:** $\text{RVAE}_{\text{bat}} = (\text{batter\_runs} - E[R_{\text{bat}} \mid c]) - V_W \cdot (\mathbb{I}[\text{striker out}] - E[W_{\text{bat}} \mid c])$, per `is_batter_ball`. On non-striker run-outs, $-V_W$ is charged to the dismissed non-striker (`dismissed_player_id`) in their match-level total while the striker is unpenalized.
- **Bowler Delivery Value:** $\text{RVAE}_{\text{bowl}} = (E[R_{\text{bowl}} \mid c] - \text{bowler\_runs}) + V_W \cdot (\mathbb{I}[\text{bowler wicket}] - E[W_{\text{bowl}} \mid c])$, per **delivery including wides and no-balls** (eligibility counts legal balls only).
- **Secondary Metrics (Report Diagnostics):** Strike Rate, Boundary %, Dot %, Economy, Wickets/24 balls.

### FR-5: 3-Pillar Shrunk Composite Ranking & Eligibility
1. **Pressure Appearance:** a match in which the player has **≥3** high-pressure balls (batter balls or bowler deliveries). Used identically for eligibility and consistency.
2. **Eligibility Floors:** ≥300 total balls (`is_batter_ball` / `is_legal_ball`), ≥80 high-pressure balls, ≥10 pressure appearances.
3. **Pool-Size Guard:** Pipeline reports eligible pool sizes and **halts** if fewer than 30 batters or 30 bowlers qualify (thresholds then revisited explicitly, not silently).
4. **Empirical Bayes Shrinkage:** $B_i$ shrinks toward the role/phase prior; $P_i$ shrinks toward the player's own shrunk $B_i$.
5. **3-Pillar Composite** (z-scores computed over the eligible pool):
   - **Pillar 1 — High-Pressure Execution $\hat{P}_i$ (`0.65`)**.
   - **Pillar 2 — Gated Galton Retention Uplift $\Delta_i^{\text{adj}}$ (`0.15`):** $\Delta_{\text{resid}, i} = \hat{P}_i - (\alpha + \beta \hat{B}_i)$ using pool OLS expectation ($\beta \in [0, 1]$ clipped) so elite-baseline players are not penalized by regression to the mean (raw $\Delta_{\text{raw}} = \hat{P}_i - \hat{B}_i$ is still exported for diagnostics). Positive $\Delta_{\text{resid}, i}$ is multiplied by gate $g_i = \text{clip}\left(\frac{\hat{B}_i - Q_{25}(\hat{B})}{Q_{50}(\hat{B}) - Q_{25}(\hat{B})}, 0, 1\right)$ (zero credit at the pool's 25th-percentile baseline, full credit at the median). Negative $\Delta_{\text{resid}, i}$ is never damped.
   - **Pillar 3 — Consistency $C_i$ (`0.20`):** $z$-score of shrinkage-aware match-level lower confidence bound $\text{LCB}_i = \hat{P}_i - 0.84 \cdot \frac{\sum_{\text{hp}} w_t}{\sum_{\text{hp}} w_t + k_P} \cdot SE_{\text{match}, i}$ over pressure appearances (`positive_match_hit_rate` is retained as a diagnostic CSV column only).
6. **Role & Phase Fairness:** Pure merit ranking (no quotas), with role/phase composition diagnostics.

---

## 4. Validation & Acceptance Criteria

| # | Check | Pass threshold |
|---|---|---|
| 1 | WP calibration (5-fold grouped CV) | Brier ≤ 0.20 (2nd innings) / ≤ 0.24 (1st innings); max calibration-decile gap ≤ 0.08; zero train/test match overlap |
| 2 | Pressure regime divergence | Reported as a diagnostic (wicket rate, dot %, boundary %, run rate, Low vs. High). Fails only if High-pressure balls show **no** difference on every metric (p > 0.05 for all) — i.e., the index is uninformative |
| 3 | Split-half reliability (`2022–24` vs `2025–26`; odd vs even `match_id`) | Spearman ρ on players eligible in both halves (relaxed floors: ≥150 balls, ≥40 HP balls, ≥5 HP apps): primary shrunk pressure skill $\hat{P}_i$ target ≥ 0.30 across splits; full 3-pillar composite ρ reported alongside |
| 4 | Match-clustered bootstrap (1,000 draws) | Reported: 90% CIs and Top-10 inclusion probability for Top-15 candidates. Resamples matches **at the ranking stage only** (WP and RVAE held fixed), which understates total uncertainty — stated in the report |
| 5 | Sensitivity (HP cutoff 20/25/30%; shrinkage 0.5×/1×/2×; IPL-only vs IPL+T20I) | Reported: Top-10 Jaccard overlap and Spearman ρ vs. default; players stable across ≥4 of 5 variants flagged as "robust" |

### Success Definition & Alignment with Round 1 Problem Statement PDF
- **Unstop Dropdown Readiness:** `top10_batters.csv` and `top10_bowlers.csv` output strictly ordered Ranks `1..10` with unique `player_id`, `player_name`, `teams`, `role`, `composite_score`, pillar scores ($\hat{P}_i$, $\hat{B}_i$, $\Delta_i^{\text{adj}}$, $C_i$), sample volumes, and traditional baseline vs. pressure splits (SR/Boundary%/Dot% or Economy/Wkts/Dot%).
- **5-Section Methodology Report Alignment (`outputs/methodology_summary.md` & `outputs/charts/`):**
  1. **Pressure definition:** Formula, feature importance, and regime divergence table/chart (`regime_divergence.png`).
  2. **Performance measurement:** Context-adjusted `RVAE`, $V_W$ table, and 3-pillar scoring logic.
  3. **Fair comparisons:** Sample-size eligibility funnel, Empirical Bayes shrinkage effect (`shrinkage_diagnostic.png`), role/phase breakdown, and IPL (`1.0`) vs. Full-Member T20I (`0.85`) handling.
  4. **Evidence for your Top 10:** Full Top-10 comparison tables and baseline-vs-pressure scatter/CI plots (`top10_batters_ci.png`, `top10_bowlers_ci.png`, `baseline_vs_pressure_scatter.png`).
  5. **Reliability and limitations:** WP calibration (`wp_calibration.png`), split-half Spearman $\rho$, bootstrap uncertainty notes, and sensitivity analysis (`sensitivity_summary.png`).
- `pytest` suite passes 100% on synthetic edge-case fixtures and data-contract invariants.
