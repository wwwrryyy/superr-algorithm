# System Architecture: SupeRR Selector Season 2 — Pressure Reliability Pipeline

## 1. High-Level Pipeline Flow

```mermaid
flowchart TD
    A["Data Pack CSVs (201k balls, 883 matches)"] --> B["ingest.py: Filter Top-Tier (799 matches) & Enforce Contracts"]
    B --> C["state.py: Pre-Ball Match State, DLS Allotments, Phases"]
    C --> D["pressure.py: Grouped-CV Logistic WP + Leverage + Crisis Signals"]
    C --> E["valuation.py: Situation-Conditioned Baselines & RVAE"]
    D --> F["ranking.py: Regime Split, EB Shrinkage, Pool Guard & 3-Pillar Score"]
    E --> F
    F --> G["validation.py: 5-Check Suite, Bootstrap CI & Sensitivity"]
    F --> H["reporting.py: Top-10 CSVs, Charts & Methodology Summary"]
    G --> H
```

---

## 2. Environment & Directory Layout

- **Python Runtime:** Python `3.13.13` in an isolated project `.venv`.
- **Dependencies (`requirements.txt`):** `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `pytest`.

```text
rajasthan-algo/
├── Data Pack/                     # Read-only raw datasets
├── .venv/
├── PRD.md
├── ARCHITECTURE.md
├── requirements.txt
├── src/
│   └── superr_pressure/
│       ├── __init__.py
│       ├── config.py              # PipelineConfig dataclass (all parameters & weights)
│       ├── ingest.py              # Loading, top-tier filter, match status, ball/wicket accounting
│       ├── state.py               # Pre-ball state, DLS allotments, phase assignment
│       ├── pressure.py            # WP models, leverage, crisis signals, Pressure Index, regimes
│       ├── valuation.py           # Situation-conditioned expected runs/wickets, V_W, RVAE
│       ├── ranking.py             # Shrinkage, gate, consistency, eligibility, pool guard, Top-10
│       ├── validation.py          # Calibration, divergence, split-half, bootstrap, sensitivity
│       ├── reporting.py           # CSV/JSON exports, figures, Markdown summary
│       └── cli.py                 # End-to-end runner
├── tests/
│   ├── test_ingest_accounting.py
│   ├── test_state_dls.py
│   ├── test_pressure.py
│   ├── test_valuation_ranking.py
│   └── test_pipeline_e2e.py
└── outputs/
    ├── tables/                    # top10_batters.csv, top10_bowlers.csv, all_candidates_*.csv
    ├── validation/                # validation_metrics.json, sensitivity.csv, bootstrap_ci.csv
    ├── charts/
    └── methodology_summary.md
```

---

## 3. Data Contracts & Accounting Specifications

### 3.1 Team Tiers & Match Status (`ingest.py`)
- **IPL Teams (10):** `Chennai Super Kings`, `Delhi Capitals`, `Gujarat Titans`, `Kolkata Knight Riders`, `Lucknow Super Giants`, `Mumbai Indians`, `Punjab Kings`, `Rajasthan Royals`, `Royal Challengers Bengaluru`, `Sunrisers Hyderabad`.
- **Full-Member T20I Teams (12):** `Afghanistan`, `Australia`, `Bangladesh`, `England`, `India`, `Ireland`, `New Zealand`, `Pakistan`, `South Africa`, `Sri Lanka`, `West Indies`, `Zimbabwe`.
- **Filter Rule:** Keep a match iff both teams are IPL (`comp_tier="IPL"`, `comp_weight=1.00`) or both are Full Members (`comp_tier="T20I"`, `comp_weight=0.85`).
- **Super Over Exclusion:** Drop rows with `innings > 2`.
- **Match Status** (mutually exclusive, evaluated in order across the 799 top-tier matches):
  1. `is_no_result` (`37` matches): `result` contains `"No Result"` or `"Abandoned"` (case-insensitive) → excluded from everything.
  2. `is_tie` (`7` matches: `18532`, `21176`, `28962`, `34429`, `40725`, `45512`, `50359`): `result` matches `"Tied|Super Over"` (case-insensitive) → excluded from WP training only; included in pressure scoring and rankings. *(Note: `21176` and `28962` contain `"Super Over"` without the word `"Tied"` in `result`.)*
  3. `is_decisive` (`755` matches): `win_team_id.notna()` and not 1–2 → used for WP training and everything else.

### 3.2 Ball & Run Accounting (`ingest.py`)
Sort within `(match_id, innings)` by `innings_ball_num` (verified strictly monotonic). Never use `over_ball_num` as a legal-ball counter.

| Derived Column | Exact Formula | Reason |
|---|---|---|
| `extras_clean` | `extras_type.fillna("None")` | Clean categorical |
| `is_legal_ball` | `~extras_clean.isin(["wide", "Overstep", "other"])` | Verified: all but 4 overs have exactly 6 legal balls |
| `is_batter_ball` | `extras_clean != "wide"` | No-balls count as balls faced |
| `team_runs_ball` | `runs + extras1_runs + extras_2_runs` | Team score increment |
| `batter_runs_ball` | `runs` | Excludes extras |
| `bowler_runs_conceded` | `runs + np.where(extras_clean.isin(["wide","Overstep","other"]), extras1_runs, 0)` | Excludes byes, legbyes, `Penalty`, no-ball `extras_2_runs` |
| `is_valid_wicket` | `is_wicket == True` | Ignores 12 anomalous rows |
| `bowler_wicket` | `is_valid_wicket & dismissal_type.isin(["Caught","Bowled","LBW","Stump","Hit Wicket"])` | Excludes run-outs, retirements, obstruction |
| `striker_out` | `is_valid_wicket & (dismissed_player_id == striker_id)` | Ball-level batter wicket |
| `nonstriker_out` | `is_valid_wicket & (dismissed_player_id == non_striker_id)` | Non-striker run-outs |

### 3.3 Pre-Ball State, DLS & Phase (`state.py`)
Within each `(match_id, innings)`, cumulative sums are shifted by one row (`cumsum() - current`) so features reflect state **before** delivery $t$:
- `legal_balls_before`, `wickets_lost_before` (clip `[0, 9]`), `team_score_before`.
- `allotted_balls`:
  - Innings 1: `first_inn_revised_overs` if non-null else `120`.
  - Innings 2: `second_inn_revised_overs` if non-null, **else `first_inn_revised_overs` if non-null**, else `120`. *(Required for `16753` and `19959`: 2nd innings were 66 legal balls but `second_inn_revised_overs` is null.)*
  - Values are already in balls (`90.0` → 90), never multiplied by 6.
- `balls_remaining = max(allotted_balls - legal_balls_before, 1)`.
- `target` (Innings 2): `revised_target` if non-null else `innings_1_total + 1`; `runs_needed = max(target - team_score_before, 1)`.
- **Phase** with `A = ceil(allotted_balls / 6)` overs and `overid` (1-indexed):
  - `PP`: `overid <= ceil(0.3 * A)`
  - `DEATH`: `overid > A - min(5, ceil(0.25 * A))`
  - `MID`: otherwise
  - For `A = 20`: PP 1–6, MID 7–15, DEATH 16–20.
- `wkt_band`: `0–2`, `3–5`, `6+` (from `wickets_lost_before`).
- `rrr_band`: in Innings 2, `rrr = 6 * runs_needed / balls_remaining` mapped to `<8`, `8–10`, `10–12`, `>12`; in Innings 1, literal `"INNINGS_1"` (never `NaN`, preventing `pandas.groupby` from dropping Innings 1 rows).

---

## 4. Core Modeling Modules

### 4.1 Hybrid Pressure Engine (`pressure.py`)
1. **Win-Probability Models:**
   - Separate L2-regularized `LogisticRegression` per innings, fit on `is_decisive` matches with `GroupKFold(n_splits=5)` grouped by `match_id`. Label = batting team won.
   - **Innings 1 features:** `frac_remaining = balls_remaining / allotted_balls`, `wickets_lost_before`, `score_vs_par` (team score minus expected cumulative score at that tier/venue/ball, computed from training folds only), `wickets_lost_before * frac_remaining`.
   - **Innings 2 features:** `log1p(runs_needed)`, `frac_remaining`, `wickets_in_hand`, `rrr_capped = min(rrr, 36)`, `rrr_capped - par_rr`, `log1p(runs_needed) * frac_remaining`.
   - **Predictions:** out-of-fold for decisive matches; **mean of the 5 fold models** for tie matches.
   - **Monotonicity audit (not a constraint):** scikit-learn LR cannot enforce monotonicity, so a grid test asserts $WP_2$ is non-increasing in `runs_needed` and in `wickets_lost_before`, and $WP_1$ non-increasing in `wickets_lost_before`, over the operating range. Failure aborts the run.
2. **Leverage:** for outcomes $o \in \{\text{wicket}, 0, 1, 2, 4, 6, \text{wide}\}$ with empirical frequencies $p(o \mid \text{phase})$:
   $$L_t = \sum_{o} p(o \mid \text{phase}) \cdot \left| WP(\text{state}_{t+1} \mid o) - WP(\text{state}_t) \right|$$
   Wide: +1 run, no legal ball consumed. Wicket: +0 runs, +1 wicket, +1 legal ball.
3. **Crisis signal (Innings 1):**
   - `wkt_excess = max(wickets_lost_before - expected_wickets_at_ball, 0)`, `score_def = max(-score_vs_par, 0)`
   - `crisis = 1.25 * (wkt_excess / std(wkt_excess)) + 0.75 * (score_def / std(score_def))` (excess wickets weighted above scoring deficit, clamping early favorable starts to 0).
4. **Pressure Index:**
   - `lev_adj = L * (0.30 + 0.70 * progress)` in Innings 1 (`progress = 1 - frac_remaining`) so opening `0/0` overs do not dominate leverage; Innings 1 `raw = 0.35 * pct(lev_adj) + 0.65 * pct(crisis)`.
   - Innings 2: `raw = pct(L)`.
   - Knockout: `raw = min(1.0, raw * 1.15)` if `knock_out == 1`.
   - `pressure_index = pct(raw)` **within innings** (deliberate parity: each innings contributes exactly 25% high-pressure balls).
5. **Regimes:** `is_high_pressure = pressure_index >= 0.75`; otherwise baseline.

### 4.2 Situation-Conditioned Valuation (`valuation.py`)
1. **Expected runs & wickets:** For context $c = (\text{comp\_tier}, \text{season\_band}, \text{venue\_id}, \text{innings}, \text{phase}, [\text{pace\_or\_spin for bowlers}], \text{wkt\_band}, \text{rrr\_band})$, estimate $E[R \mid c]$ and $E[W \mid c]$ with hierarchical shrinkage up the chain `full context → drop venue → drop season_band → drop comp_tier → drop rrr_band → (extra_root + innings, phase, wkt_band) [→ pace_or_spin root (m=5) for bowlers] → global prior`:
   $$\hat{\mu}_c = \frac{n_c \bar{y}_c + m \, \hat{\mu}_{\text{parent}(c)}}{n_c + m}$$
   - Batter expectations are fit on `is_batter_ball` rows; bowler expectations on **all deliveries** (wides & no-balls included) root-conditioned on `pace_or_spin` so Pace and Spin bowlers are evaluated strictly against peers of the same bowling type.
   - Conditioning on `wkt_band` and `rrr_band` means a batter chasing 13 an over is compared with the average batter chasing 13 an over — aggression demanded by the situation is not penalized.
2. **Wicket cost $V_W(\text{innings}, \text{phase}, \text{wkt\_band})$:** average remaining-innings runs at $(\text{ball}, w)$ minus at $(\text{ball}, w+1)$ estimated strictly from **unconstrained Innings-1 decisive matches** (avoiding Innings-2 chase-target censoring), smoothed and clipped to `[4, 20]`.
3. **Delivery RVAE:**
   - $\text{RVAE}_{\text{bat}, t} = (\text{batter\_runs}_t - E[R_{\text{bat}} \mid c_t]) - V_W \cdot (\text{striker\_out}_t - E[W_{\text{bat}} \mid c_t])$
   - Non-striker run-outs: the dismissed non-striker is charged $-V_W$ as a standalone event in their match totals (no ball faced, no expectation offset); the striker is not charged.
   - $\text{RVAE}_{\text{bowl}, t} = (E[R_{\text{bowl}} \mid c_t] - \text{bowler\_runs}_t) + V_W \cdot (\text{bowler\_wicket}_t - E[W_{\text{bowl}} \mid c_t])$

### 4.3 Shrinkage, Composite & Eligibility (`ranking.py`)
For each player $i$ (by `player_id`):
1. **Observation weight:** $w_t = w_{\text{comp}} \cdot w_{\text{year}}$.
2. **Role prior $\mu_{\text{role}(i)}$:** weighted mean RVAE of players with the same dominant role (batters: `top` 1–3, `middle` 4–5, `finisher` 6+; bowlers: dominant phase × `pace_or_spin`).
3. **Shrinkage:**
   - $\hat{B}_i = \frac{\sum_{\text{base}} w_t \text{RVAE}_t + k_B \mu_{\text{role}(i)}}{\sum_{\text{base}} w_t + k_B}$
   - $\hat{P}_i = \frac{\sum_{\text{hp}} w_t \text{RVAE}_t + k_P \hat{B}_i}{\sum_{\text{hp}} w_t + k_P}$
   - $k_B, k_P$ estimated by method-of-moments (between-player variance vs. within-player noise); `config.py` holds a `shrinkage_scale` multiplier for sensitivity runs.
4. **Gated Galton retention uplift (`ranking.py::compute_composite_components`, shared with bootstrap):** fit $\hat{E}[P \mid B] = \alpha + \beta B$ ($\beta \in [0, 1]$ clipped) across the eligible pool; residual $\Delta_{\text{resid}, i} = \hat{P}_i - (\alpha + \beta \hat{B}_i)$ (`delta_raw = \hat{P}_i - \hat{B}_i` preserved as diagnostic). If $\Delta_{\text{resid}, i} > 0$: $\Delta_i^{\text{adj}} = g_i \Delta_{\text{resid}, i}$ with $g_i = \text{clip}\left(\frac{\hat{B}_i - Q_{25}}{Q_{50} - Q_{25}}, 0, 1\right)$ using eligible-pool quantiles of $\hat{B}$; else $\Delta_i^{\text{adj}} = \Delta_{\text{resid}, i}$.
5. **Shrinkage-aware Consistency $C_i$:** over pressure appearances (matches with ≥3 high-pressure balls): weighted match-level SE $s_i$ (using effective sample size), shrinkage reliability weight $\alpha_i = \frac{\sum_{\text{hp}} w_t}{\sum_{\text{hp}} w_t + k_P}$, $\text{LCB}_i = \hat{P}_i - 0.84 \, \alpha_i \, s_i$; $C_i = z(\text{LCB}_i)$ (`positive_match_hit_rate` exported as diagnostic only).
6. **Composite:** $S_i = 0.65\,z(\hat{P}_i) + 0.15\,z(\Delta_i^{\text{adj}}) + 0.20\,C_i$ — all z-scores over the eligible pool, separately for batters and bowlers.
7. **Eligibility:** ≥300 balls (`is_batter_ball` / `is_legal_ball`), ≥80 high-pressure balls, ≥10 pressure appearances (same ≥3-ball definition as step 5).
8. **Pool guard:** log pool sizes; raise `InsufficientPoolError` if < 30 batters or < 30 bowlers are eligible.

---

## 5. Validation & Reporting (`validation.py`, `reporting.py`)

| # | Check | Implementation | Pass threshold |
|---|---|---|---|
| 1 | WP calibration | Grouped 5-fold Brier, log-loss, AUC, 10-bin reliability | Brier ≤ 0.20 (inn 2) / ≤ 0.24 (inn 1); max decile gap ≤ 0.08; zero fold match overlap |
| 2 | Regime divergence | Low vs High: run rate, dot %, boundary %, wicket rate; two-proportion / Welch tests | Fail only if all four p > 0.05 |
| 3 | Split-half reliability | Rerun ranking on `2022–24` vs `2025–26` and odd vs even `match_id` with relaxed floors (≥150 balls, ≥40 HP balls, ≥5 HP apps) | Primary $\hat{P}_i$ Spearman ρ ≥ 0.30; composite ρ reported alongside |
| 4 | Bootstrap | 1,000 `match_id` cluster resamples **at the ranking stage only** (WP, pressure, RVAE fixed) | Reported (90% CI, Top-10 inclusion prob.); report states this understates total uncertainty |
| 5 | Sensitivity | HP cutoff 20/25/30%; `shrinkage_scale` 0.5/1/2; IPL-only | Reported Jaccard & ρ; players in Top-10 in ≥4 of 5 variants flagged "robust" |

### 5.2 Output Schemas & Report Mapping (`reporting.py`)
- **`outputs/tables/top10_batters.csv` & `top10_bowlers.csv`:**
  Columns: `rank` (`1..10`), `player_id`, `player_name`, `teams`, `primary_role`, `composite_score`, `p_rvae_shrunk`, `b_rvae_shrunk`, `delta_raw`, `delta_resid`, `gate_weight`, `delta_gated`, `consistency_score`, `lcb_match_rvae`, `positive_match_hit_rate`, `total_balls`, `hp_balls`, `hp_appearances`, `base_sr_or_econ`, `hp_sr_or_econ`, `base_boundary_or_dot_pct`, `hp_boundary_or_dot_pct`, `ci90_low`, `ci90_high`, `top10_boot_prob`, `robust_flag`.
- **`outputs/charts/`:**
  `wp_calibration.png`, `regime_divergence.png`, `shrinkage_diagnostic.png`, `baseline_vs_pressure_scatter.png`, `top10_batters_ci.png`, `top10_bowlers_ci.png`, `sensitivity_summary.png`.
- **`outputs/methodology_summary.md`:**
  Structured directly into the **5 mandatory sections** specified on Page 2 of the Round 1 Problem Statement PDF:
  1. *Pressure Definition*
  2. *Performance Measurement*
  3. *Fair Comparisons*
  4. *Evidence for Your Top 10*
  5. *Reliability and Limitations*

---

## 6. Testing Strategy (`pytest`)
- **`test_ingest_accounting.py`:** `Rashid Khan` `4722` ≠ `20172`; `wide`, `Overstep` + `extras_2_runs`, `other`, `Penalty`; `is_wicket == False` with `dismissed_player_id`; non-striker `RunOut`; `Obstracting` spelling; tie vs no-result vs decisive status classification (`40725` → tie, included in scoring, excluded from WP training).
- **`test_state_dls.py`:** revised columns treated as balls; `16753` innings 2 allotted = 66 (inherits first-innings value); pre-ball shift (no leakage); phase boundaries for `A = 20`, `A = 11`, `A = 5`; `innings > 2` excluded.
- **`test_pressure.py`:** monotonicity grid; need-12-off-6 leverage > need-45-off-6 leverage; tie matches scored via fold-model mean; exactly 25% HP within each innings.
- **`test_valuation_ranking.py`:** $V_W$ larger at `wkt_band 3–5` in PP than `0–2` at DEATH; RVAE sums to ~0 per context cell; `pace_or_spin` root-isolates Pace vs. Spin bowler expectations; gate gives zero positive uplift below pool Q25; Galton retention residual & shrunk LCB consistency; EB pulls small samples toward baseline; pool guard raises on tiny fixture.
- **`test_pipeline_e2e.py`:** deterministic run on a fixture slice; schema checks; unique Top-10 IDs; artifacts written.

---

## 7. Known Risks & Mitigations
- **Death-specialist skew:** death overs carry high leverage. *Mitigation:* phase and state conditioning in RVAE, role priors, composition diagnostics.
- **Impact Player era scoring inflation (2023+):** *Mitigation:* `season_band` in context.
- **Unrecorded venue/pitch changes:** *Mitigation:* venue × season-band hierarchical smoothing.
- **Over-conditioning sparsity:** adding `wkt_band` × `rrr_band` fragments cells. *Mitigation:* hierarchical shrinkage toward `(innings, phase, wkt_band)`; report cell-size distribution.
- **Scorer anomalies:** 4 overs with ≠6 legal balls and row `17555` (`extras_2_runs` on a normal ball) are tolerated as-is; impact is negligible and documented.
