# Analysis protocol, v6 (frozen by the tag `v6.0-protocol`)

This file fixes, before the runs, what the v6 study tests and how. It is frozen by
the tag `v6.0-protocol`; the 2026 holdout is not loaded, plotted or summarised
before that tag. Results on 2025 are exploratory (2025 has already been seen);
results on 2026 are confirmatory. The fields left open in the draft were completed from the
2025 runs before the freeze (Freeze record).

## Research questions and hypotheses

| ID | Question | Hypothesis (direction not assumed) | Primary measure |
| --- | --- | --- | --- |
| RQ1 | How does real weather-forecast error change each family's load error and ranking? | H1: the increase from observed to forecast weather differs between families | Pooled RMSE (MW) against weather MAE (degF) |
| RQ1b | Model property or train/test mismatch? | H2: training on forecast weather shrinks the degradation of trained models | RMSE change, forecast->forecast vs observed->forecast |
| RQ2 | How much local history do trained models need to beat a zero-shot model? | H3: a break-even history exists between 14 and 730 days | Shortest history whose 95% CI of (trained - Chronos-2) RMSE is below 0 |
| RQ3 | Does weather quality move that break-even? | H4: the break-even differs between observed and lead-2 weather | n*(lead 2) - n*(observed) on the RQ5 curve, bootstrap CI; grid version reported too |
| RQ4 | What explains Chronos-2's ISO-NE price advantage? | H5: it shrinks with forecast weather and against the LEAR ensemble; most of it is daily level | MAE gap; level share of the MSE gap |
| RQ5 | Can the break-even be predicted from weather-forecast error? | H6: the fitted curve predicts break-even on unseen data | 2026 cells and Tetouan, rules below |

## Experiment A (ISO-NE load factorial)

* Windows: six 28-day windows of 2025 starting Jan 1, Mar 1, May 1, Jul 1, Sep 1, Nov 1 (`configs/isone_factorial.yaml`).
* Histories: 14, 30, 91, 182, 365, 730 days (`--history-days`).
* Test weather: SMD observed; Open-Meteo lead 0; GFS leads 1, 2, 3 (`--test-weather-variants`, one fit scored under all).
  Lead 2 is the primary operational condition (always published before the origin). Lead 1 is an optimistic
  sensitivity (not published in time for the last ~6 h of the horizon). Lead 0 is never operational: it measures
  the station/source mismatch only. Lead 3 is a degraded condition.
* Weather error w of a test weather = mean over the 8 zones of the dry-bulb MAE (degF) against SMD observed,
  over the hours whose weather enters the test forecasts (`analysis/weather_error.py`); 0 for observed weather.
* Training weather: SMD observed; GFS lead 2 (`--train-weather`), subject to D1.
* Models: gradient boosting (set B), LSTM (set B, 3 seeds: 42, 43, 44), Chronos-2 with weather, calendar and holiday covariates; references Chronos-Bolt small and gradient boosting in `calendar_history` (no weather).
* Holiday features for every model: US federal holidays on their actual and observed dates (`is_holiday`) and
  bridge days, the day after Thanksgiving, Dec 24 and Dec 31 (`is_bridge`), on the local New York calendar.
* Short-history rule (histories under 90 days): validation = last 25% of the history; LSTM trained for `short_history_epochs` epochs, final weights kept. `short_history_epochs` = median `best_epoch` of the 730-day LSTM runs: **9** (median 9.5 over the 16 runs of both arms, 2 seeds, 4 windows, rounded down; set in commit d660d9a before any short-history LSTM run).
* Chronos-2 context: min(512 h, data since `test_start - history`).

## Experiment B (ISO-NE price)

* Forecast weather: GFS lead 2, load-weighted system series, on the test days (`configs/isone_price_v6.yaml`).
* LEAR ensemble: windows 56, 84, 364, 728 days, recalibrated daily.
* Memory test: Chronos-2 context 8,192 h vs 2,048 h.
* Decomposition: daily MSE = level + shape (`analysis/price_decomposition.py`); level share of each model's MSE gap to Chronos-2 with a 7-day block bootstrap CI.
* Regimes from prices up to D-1: trend (28-day mean vs the 28 days before, +-10%); volatility (28-day std of daily means vs the 2023-24 median of the same statistic). Spike days descriptive only.

## Statistics

* Load pairs: Diebold-Mariano, HLN, Newey-West 168 h; Holm over the 8 zones.
* Price pairs: multivariate DM, Newey-West 7 days; Holm over markets.
* Cells, break-even, curves: moving-block bootstrap over test days, 7-day blocks, 2,000 resamples, applied to all cells at once (`analysis/breakeven.py`).
* "Beats" = significant after adjustment; otherwise "lower error". LSTM gaps under two seed standard deviations are not called differences.

## RQ5 curve and out-of-sample rules

Fitted on nRMSE (%) of the 2025 cells, trained on observed weather:

    trained:     a + b * n^(-alpha) + s_T * w
    foundation:  c + s_FM * w
    n*(w) = (b / (c - a + (s_FM - s_T) * w))^(1/alpha), none if the denominator <= 0

* Frozen parameters: not applicable. The curve is replaced by the ex-ante rule H6' (amendment 3); `rq5_fit.json` is kept as an exploratory 2025 result.
* 2026 test: cells with 91 and 730 days of history, observed and lead-2 weather. Pass if the observed gap has the predicted sign and lies inside the 95% prediction interval (bootstrap parameter spread + residual SD) in at least 3 of 4 cells.
* Tetouan test (weaker, reported as such): predicted n*(0) against the first rolling window in which the best tree ensemble matches the zero-shot models.

## Decision rules

| ID | Decision | If yes | If no |
| --- | --- | --- | --- |
| D1 | Dew point archived for 2023? | (resolved, no) | Open-Meteo GFS archive, checked 2026-12-21: dew point at leads 1-3 from 2024-01-20, temperature from 2021. The forecast-training arm trains on hours from 2024-01-20 only; every history up to 365 days is covered except the January window (346 days). Arms are compared at equal effective history (`train_origins_used`). |
| D2 | Lead 1 published before every origin it serves? | (resolved, no) | Lead 1 is an optimistic sensitivity: runs publish 4-6 h after initialisation, so the last ~6 h of a 24-h horizon use an unpublished run. The Single Runs API, which could replay exact runs, archives GFS only from April 2026 |
| D3 | Full 2026 SMD year published at the freeze? | Full-year holdout | Mechanical rule, fixed before opening (Freeze record): windows and days with complete data only |
| D4 | LSTM grid fits the time budget? | 3 seeds, 6 windows | 2 seeds or windows Jan, Apr, Jul, Oct |
| D5 | Checkpoint released before 2026-01-01? | In the holdout | 2025 only |
| D6 | Chronos-2's price advantage survives B1-B2? | Report what remains and its decomposition | Report it as baseline- and proxy-dependent |
| D7 | Break-even within 730 days? | Report it with CI | "No break-even within 730 days"; extend to the history available for late-2025 windows |

## Phase 0 record (2026-12-21)

* Data: SMD workbooks 2023 and 2024 identical to v5 (SHA-256 db787a1a..., 977d9677...). 2025 was republished by
  ISO-NE on 2026-11-20 (SHA-256 d9c8d510...); against the v5 file, load differs by at most 0.1 MW and prices not at
  all, so v5 and v6 results are comparable.
* Weather error over the 2025 test hours (mean over zones of dry-bulb MAE, degF): lead 0 1.50, lead 1 2.88,
  lead 2 3.27, lead 3 3.49. Lead-0 MAE is 46% of the lead-2 MAE: a ratio of two measured errors, not an additive share of the lead-2 error (MAE does not decompose, and lead 0 is itself a model analysis with its own error, not a perfect observation). Load-weighted system
  series vs SMD system weather (lead 2): MAE 2.40 degF, correlation 0.988.

## Amendments after the 2025 runs (2026-12-22/23, before any 2026 data was loaded)

These changes were made after looking at 2025 results, so every 2025 finding that depends on them is
exploratory. They are fixed here, before the freeze, for the confirmatory 2026 test.

1. **Compute (D4 applied).** Chronos-2 costs ~0.6 s per forecast on the 2-CPU workspace, so all foundation-model
   cells are scored at origins 09:00 and 21:00 only (`configs/isone_factorial_fm.yaml`); every comparison uses
   these origins (`breakeven.py --origin-hours 9 21`). On the v5 forecasts this subsample keeps the ranking of
   the full evaluation. The LSTM runs 2 seeds on 4 windows (Jan, May, Jul, Nov).
2. **Weather axis.** Real leads span only 1.5-3.4 degF, so two synthetic AR(1) noise levels (5 and 7 degF,
   `analysis/make_noisy_weather.py`) were added, labelled synthetic throughout.
3. **RQ5 replaced.** The power-law curve assumes error falls with history; it does not (3-6 months of history is
   worse than 2 weeks for both trained families). The share of test load outside the training range explains the
   per-window gap (R^2 0.56; log history 0.11), but uses future load, so it is explanatory only. The confirmatory
   hypothesis replacing H6 is an ex-ante rule:
   * **H6' (ex-ante model choice).** Per origin and zone, use the zero-shot model if the target month does not
     occur in the training data or the lead-2 forecast temperature at the target hour lies outside the training
     temperature range; otherwise use the trained model. On 2026 the rule must have RMSE no higher than the
     better of the two models in at least 10 of the 12 history x weather cells (gradient boosting and LSTM
     separately), and lower than the worse of the two in all 12.
   * Weather error w in any rule is the forecast product's historical mean error, never the realized error.
4. **RQ3 primary test.** With RQ5 replaced, RQ3 is tested on the grid: gap at each history under observed vs
   lead-2 and noise weather, with block-bootstrap CIs.

## Freeze record

Fixed on 2026-12-23, before the 2026 SMD file was downloaded. The tag `v6.0-protocol` marks the commit that
adds this section; its hash is the tag's.

**Models and checkpoints (D5).** All released before 2026-01-01, weights pinned by the SHA-256 of
`model.safetensors` (identical on `main` at the freeze; the 2026 commits to the Chronos repositories change
documentation only):

| Model | Hugging Face repository | Created | Revision used | Weights SHA-256 |
| --- | --- | --- | --- | --- |
| Chronos-2 | amazon/chronos-2 | 2025-10-30 | 915ec4364a | ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42 |
| Chronos-Bolt small | amazon/chronos-bolt-small | 2024-11-25 | a910a04544 | 06a6a19bbe74bc10a9cd193bd4bf2bf638ae07f7e0d51653ae7ab8ea968a21dd |
| TimesFM-2.5 200M | google/timesfm-2.5-200m-pytorch | 2025-09-02 | 1d952420fb (last commit 2025-10-02) | 2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8 |

TimesFM-2.5 (package `timesfm` 3.0.2) is a second zero-shot family, added after the 2025 Chronos-2 runs. It takes
the same weather and calendar covariates through the package's in-context regression ("xreg + timesfm",
`foundation._timesfm_batch`), context min(512 h, history). Its results on 2025 and 2026 are secondary: they test
whether the findings are specific to Chronos-2, and no confirmatory claim below depends on it.

**2026 data (D3).** The 2026 SMD file is the one ISO-NE posts at
`/static-assets/documents/100032/2026_smd_hourly.xlsx` (posted 2026-12-18), downloaded after the tag with its
SHA-256 recorded. `analysis/holdout_months.py` then applies, mechanically:

* load windows: 28 days from Jan 1, Mar 1, May 1, Jul 1, Sep 1 and Nov 1 2026 (LSTM: Jan 1, May 1, Jul 1, Nov 1);
  a window is kept only if every hour of its 28 days plus the 24-h horizon has load, dry bulb and dew point in
  all eight zones; an incomplete window is dropped, never replaced;
* price: from 2026-01-01 to the last day D such that every day up to D has a DA LMP for each hour.

The script reports completeness only and writes these fields into the holdout configs; the one commit after the
tag that precedes the results changes nothing else. Lead-2 forecasts for 2026 come from the same fetch script
(`scripts/run_holdout_2026.sh data`).

**Runs (`scripts/run_holdout_2026.sh`).** Configs `configs/isone_holdout2026*.yaml` and
`configs/isone_price_holdout2026*.yaml` are the 2025 configs with the 2026 file and windows. Gradient boosting:
6 histories x both training arms, sets `weather_time_history` and `calendar_history`. LSTM: 6 histories,
observed training weather, seeds 42 and 43. Zero-shot: Chronos-2, Chronos-Bolt small and TimesFM-2.5 at 730 and
14 days, origins 09:00 and 21:00. Test weather: SMD observed and GFS lead 2. Price: naive, LEAR, LEAR ensemble
and Chronos-2, under observed and lead-2 weather.

**Confirmatory claims on 2026.** Each is reported as replicated or not replicated, whatever the result. Cells are
pooled over windows, zones and the common origins 09:00 and 21:00; CIs are the 7-day moving-block bootstrap
(2,000 resamples) of `analysis/breakeven.py`.

* **C1 (H6', ex-ante choice).** `analysis/switch_rule.py` with Chronos-2 as the zero-shot model: rule RMSE not
  above the better of the two models (tolerance 0.5% of that RMSE, fixed in the script; the strict count is
  reported too) in at least 10 of the 12 history x weather cells, and below the worse model in all 12;
  gradient boosting and LSTM separately. On 2025 the script reproduces the amendment-3 result, 12/12 for both
  (`results/v6/factorial/rule/`).
* **C2 (short histories).** At 14, 30, 91 and 182 days, under observed and lead-2 weather, the 95% CI of
  (trained - Chronos-2) RMSE lies above 0. Replicated for a family if this holds in at least 7 of its 8 cells.
* **C3 (long histories).** At 730 days under observed weather, the 95% CI of (LSTM - Chronos-2) lies below 0.
  For gradient boosting the 2025 gap was not significant (-12 MW [-23, 1]), so C3 for gradient boosting is a
  point estimate below 0, reported as "lower error", not "beats".
* **C4 (price).** Under lead-2 weather, Chronos-2's MAE is below the LEAR ensemble's (DM test, p < 0.05), and the
  daily level accounts for more than half of the MSE gap (point estimate).

Everything else on 2026 (other cells and models, the forecast-training arm, TimesFM-2.5, Chronos-Bolt) is
exploratory. The synthetic-noise arms are not run on 2026.

## Deviations after the freeze

1. **2026-12-23, scoring infrastructure only.** The weather API's daily request limit blocked the 2026 lead-2
   fetch for a day. So that the LSTM need not wait, `training.cache_deep_models` (new) saves each fitted LSTM in
   its fold folder; the LSTM is trained now with observed test weather and, once the forecasts arrive, the
   same saved models are re-loaded to score lead 2. Training, data, models and claims are unchanged; a check on
   a 2025 window gave identical forecasts from the fresh and the re-loaded model (5,376 of 5,376).

## Addendum A1: seasonal coverage at fixed training size (2026-12-23, after the freeze)

Added after the freeze, before any result of this design on 2025 or 2026 and before any 2026 load result was
looked at (the 2026 LSTM runs were in progress, unread). It answers the objection that, in the main grid,
history length and seasonal coverage move together.

* **Design.** Gradient boosting, set B, observed training weather, the six windows of 2025 and of 2026, test
  weather SMD observed and GFS lead 2. Training origins: exactly 90 days, chosen by `--train-design`
  (`rolling.train_blocks`); features use the full series, so only which targets are learned from changes:
  * `recent`: the 90 days before validation (the history-90 cell, without its data cap);
  * `same_season_last_year`: 90 days centred on the test window's centre one year earlier;
  * `opposite_season_6m`, `opposite_season_18m`: 90 days centred 182 and 547 days before that centre (recency
    controls on either side of the one-year age of the same-season set);
  * `spread`: 12 blocks of 7.5 days evenly spaced over the year before validation.
* **H7 (coverage, not volume).** Pooled RMSE over windows, zones and origins 09:00/21:00, 7-day block bootstrap:
  * H7a: `same_season_last_year` < `recent` (CI of the difference below 0);
  * H7b: `same_season_last_year` < both opposite-season sets (CIs below 0), so the gain is seasonal, not recency;
  * H7c: `spread` < `recent` (CI below 0).
  Reported per year (2025 and 2026) and replicated if it holds in both. The comparison with Chronos-2 and with
  the 365- and 730-day cells of the main grid is descriptive.
* **Status.** Not part of the frozen claims C1-C4; a pre-specified extension, labelled as added after the freeze.
2. **2026-12-23, compute.** At ~35 min per LSTM window on the 2-CPU workspace the 2026 LSTM grid (6 histories x
   4 windows x 2 seeds) exceeds a day, so 2026 runs seed 42 only (decided before any 2026 LSTM result was read).
   C1-C3 are unchanged; the rule "gaps under two seed SDs are not differences" cannot be applied on 2026 and the
   2025 seed SD is quoted instead.

## Addendum A2: strategies against fixed choices (2026-12-23, after the freeze)

Added after the freeze and after seeing the 2025 result, before any 2026 load result was read. Reviewer
question: does choosing a model pay off against always using one model?

* `analysis/switch_rule.py` now also reports, per cell: always trained, always zero-shot, the rule (C1), the mean
  of the two models (`average`), **S2** = zero-shot when not covered, otherwise the mean of the two
  (`rule_average`), and a per-forecast oracle that uses the outcome (reference only, not attainable).
* On 2025, S2 is the lowest of the attainable strategies in every one of the 24 cells (both families): the mean
  beats either model once the season is covered (gradient boosting, 730 days: 100.7 vs 104.8 MW).
* **H8 (2026, exploratory, pre-specified here):** S2 RMSE not above min(trained, zero-shot, rule) (0.5%
  tolerance) in at least 10 of 12 cells for each family.
* Continuous coverage scores (share of training days within +-15 days of the target's day of year; share of
  training hours within +-3 degF of the lead-2 forecast temperature) are reported descriptively. On 2025 the
  step from zero to any seasonal coverage carries almost all of the gap; neither score is monotone above it.

## Addendum A3: an independent system, GEFCom2012 (2026-12-23, after the freeze)

Pre-specified before any comparison on this system was run (a smoke test of one gradient-boosting cell, 730
days, was run to check the loader: 94,481 kW mean RMSE).

* **Data.** GEFCom2012 load track (a US utility, 20 zones, hourly, 2004-01-01 to 2008-06-30), as distributed
  in the `tscompdata` R package (github.com/robjhyndman/tscompdata, commit 668b345; sha256 of
  `gefcom2012_load.rda` 98e7f656..., `gefcom2012_temp.rda` 37c1934d...). Target: system load, the sum of the 20
  zones; weather: the mean of the 11 temperature stations (no station-zone map is published). The 8 weeks the
  competition withheld (2005-03 to 2006-11) stay missing; every origin whose target or inputs touch them is
  dropped (`dataset.allow_missing_targets`). Holidays: US federal. Observed weather only: no archived weather
  forecasts exist for 2007-08.
* **Windows.** Nine 28-day windows: 1 Jan, Mar, May, Jul, Sep, Nov 2007 and 1 Jan, Mar, May 2008.
* **Runs.** Gradient boosting (set B) at 14, 30, 91, 182, 365 and 730 days; the five fixed 90-day designs of A1;
  Chronos-2 and TimesFM-2.5 at 730 and 14 days, origins 09:00 and 21:00 (`configs/gefcom2012_factorial*.yaml`).
* **Tests** (observed weather, so 6 history cells):
  * G1 (C1): the rule is not above the better model (0.5% tolerance) in at least 5 of 6 cells and below the worse
    in all 6;
  * G2 (C2): at 14, 30, 91 and 182 days the CI of (gradient boosting - Chronos-2) lies above 0 in at least 3 of 4;
  * G3 (H7a-c): as in A1;
  * G4 (H8): S2 not above min(trained, zero-shot, rule) in at least 5 of 6 cells.
* **Caveat.** GEFCom2012 is public since 2012 and may be in the pretraining data of Chronos-2 or TimesFM-2.5
  (checked and reported with the results). Contamination would favour the zero-shot models in G1, G2 and G4;
  G3 compares trained models only and is unaffected.
* **Contamination, checked 2026-12-23 (before any GEFCom2012 comparison).** GEF12 (20 hourly series, 788,280
  observations, i.e. exactly these 20 zones x 39,414 hours) is in the GIFT-Eval pretraining corpus, which
  Chronos-2 used. G1, G2 and G4 on GEFCom2012 are therefore not a clean test for Chronos-2 and are reported as
  such; G3 is the generalization test. A system absent from all pretraining corpora (for example an EIA-930
  balancing area with 2026 test windows, after Chronos-2's release) would be the clean test.

**Tag record.** The tag `v6.0-protocol` points to commit d35ea8f, pushed to GitHub at 2026-12-23 15:35 UTC on
branch `freeze/v6.0-protocol`, before the 2026 file was downloaded. The tag itself was created later the same day
(as a GitHub pre-release), because the analysis session could not push tags; the commit's push time, not the tag's,
dates the freeze.
