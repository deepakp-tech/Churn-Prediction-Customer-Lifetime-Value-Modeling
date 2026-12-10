# Decisions

Each entry: the decision, the alternatives considered, and why.

---

## Phase 0 - Repair the current version

### D0.1 Pin direct dependencies in `requirements.txt`, full environment in `requirements-lock.txt`
- **Decision:** `requirements.txt` lists only the 12 packages the app imports or needs
  to unpickle the model, each pinned with `==`. `requirements-lock.txt` is the full
  `pip freeze` (49 packages) of a clean environment that passed the smoke tests.
- **Alternatives:** (a) direct pins only; (b) full freeze as `requirements.txt`.
- **Why:** The short file is readable and is what Streamlit Cloud installs. The lock
  file records the exact environment that was tested, so a later breakage can be
  traced to a changed sub-dependency.

### D0.2 Remove the caps on numpy, scipy and pandas
- **Decision:** Install the latest versions, test, then pin what worked
  (numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, shap 0.54.1, xgboost 3.4.1).
- **Alternatives:** Keep the caps and find an old pyarrow and shap that fit them.
- **Why:** The caps forced an old shap that fails on the saved XGBoost model, and the
  latest pyarrow needs NumPy 2. Pinning to old versions repeats the original problem.

### D0.3 Drop `lifetimes`, `seaborn` and `opendatasets` from `requirements.txt`
- **Decision:** Remove packages the dashboard does not import. `scikit-learn` stays,
  because unpickling an `XGBClassifier` needs it.
- **Alternatives:** Keep them so the old notebooks can still re-run.
- **Why:** `lifetimes` is unmaintained and the most likely package to break a fresh
  install. The notebooks will be archived and the LTV model replaced in Phase 4.
  The README says which extra packages the notebooks need.

### D0.4 Replace `use_container_width=True` with `width="stretch"` (5 places)
- **Decision:** Update the code to the current Streamlit API.
- **Alternatives:** Pin an older Streamlit that still accepts the old argument.
- **Why:** Pinning an old version to avoid a one-word change is how the requirements
  file broke in the first place.

### D0.5 Smoke test with Streamlit `AppTest`, committed as `tests/test_app_smoke.py`
- **Decision:** Tests assert: no exception, no `st.error` element, three tabs, `£`
  and no `$` in the KPI text, and for each of the four example customers no warning
  and the "Why this prediction?" section renders.
- **Alternatives:** A throwaway script outside the repo.
- **Why:** The app catches import errors and shows them with `st.error`, so "no
  exception" alone would miss a broken install. A committed test stops this breakage
  from returning silently. It will be rewritten when the app moves to `app/app.py`.
- **Checked:** Two deliberate breaks (wrong SHAP input; failing import) made the tests
  fail, then were reverted.

### D0.6 Replace the README metric placeholder with a note, not a number
- **Decision:** "Not reported yet. Metrics will be written by the rebuilt pipeline..."
- **Alternatives:** Delete the line.
- **Why:** Rule 6: no hand-typed metrics. The note shows the gap is deliberate. No link
  to a file that does not exist yet.

### D0.7 Python 3.12
- **Decision:** State Python 3.12 in the README. Select 3.12 on Streamlit Cloud.
- **Why:** The project convention, and the version the pins were tested with.

### D0.8 On macOS, build the venv from Anaconda's Python 3.12
- **Problem:** The XGBoost pip wheel for macOS needs `libomp.dylib`, which pip does
  not install. Tests pass in a venv built on Anaconda's Python (it ships `libomp`) and
  fail in one built on the python.org Python.
- **Decision:** Use Anaconda's Python 3.12 as the base for the local venv. Documented
  in the README setup section.
- **Alternatives:** Install Apple Silicon Homebrew in `/opt/homebrew` plus `libomp`.
  The existing Homebrew runs under Rosetta (`/usr/local`), so its `libomp` would be
  the wrong architecture for the arm64 XGBoost wheel.
- **Why:** Works with no system changes. Linux (Streamlit Cloud, later CI) uses
  `libgomp` instead, so this affects local macOS setup only. Trade-off: the local base
  interpreter differs from Streamlit Cloud's, and Linux is not yet tested here.

### Accepted warnings
- XGBoost warns that the pickled model came from an older version. Accepted: the
  models are left alone in Phase 0 and replaced later.
- pandas 3.1 warns that `reset_index(inplace=True)` (app.py line 75) is deprecated.
  It still works on the pinned pandas; the app is replaced in Phase 7.

---

## Phase 1 - Data pipeline

Counts quoted here are in `docs/DATA_QUALITY.md` and `reports/`, written by the pipeline.

### D1.1 Remove the sheet overlap only after proving it is a copy
- **Decision:** Drop the second sheet's rows up to the first sheet's last timestamp, after
  checking they are exactly the same rows (all 8 columns, counted as a multiset). If they
  are not, the pipeline stops.
- **Alternatives:** Drop all exact duplicates across the combined file, which would mix
  the overlap with genuine repeated lines.
- **Why:** The overlap is a property of how the file was exported. Handling it on its own
  keeps the duplicate decision (D1.7) separate, as the build plan asks.

### D1.2 Confirmed errors are removed before non-product codes
- **Decision:** A product purchase line worth at least £1,000, refunded by the same customer
  for the equal and opposite amount within 60 minutes, is a confirmed error. Both lines
  are removed. The refund may use any code, including M (Manual). Each refund is used once;
  a same-code refund is preferred, then the earliest. Thresholds are in `config.yaml`.
- **Alternatives:** (a) Remove non-product codes first: the M refund of the £38,970 picnic
  basket order would be deleted and the mistaken order kept. (b) Match any quick
  cancellation at any size: this would also change normal customers' return rates.
- **Why:** Only large, quickly reversed orders are clearly mistakes. Matching on amount
  rather than code catches refunds keyed in manually.
- **Purchase side must be a product line.** M charges matched by M credits are removed
  with the non-product codes instead. The totals are the same; only the step they are
  counted under differs.

### D1.3 Non-product codes are an explicit list; unknown odd codes stop the run
- **Decision:** Codes that are not 5 digits plus optional letters are removed only if listed
  in `config.yaml`. SP1002 is kept as a real product. PADS (a free add-on at £0.001 per
  line) is treated as non-product. Postage, carriage and Manual are removed (Phase 1 picks
  3A and 4A): spend means product spend.
- **Alternatives:** A pattern-only rule, which silently removes any new code.
- **Why:** The build plan says not to assume the old list was complete. Stopping forces a
  decision on every new code.

### D1.4 Upper-case a code only when its twin shares a description
- **Decision:** 85123a becomes 85123A only if 85123A exists and the two share at least one
  description (case and spacing ignored). Every lower-case code and the decision taken is
  in `reports/stock_code_case.csv`.
- **Alternatives:** Upper-case every code.
- **Why:** Without a matching description we cannot tell a typo from a different variant.

### D1.5 Zero-price lines are dropped
- **Why:** They add no revenue but would count as orders and products in Phase 2 features.

### D1.6 Returns stay on the date they happened
- **Decision:** `is_return` is a negative quantity. Net revenue = purchases - returns, with
  each return on its own date. Returns with no matching purchase (no purchase of that code
  by that customer on or before the return date) are kept and flagged
  `is_unmatched_return`.
- **Alternatives:** Move a return back to its original order, or drop unmatched returns.
- **Why:** Moving a return back puts future information into the past (leakage). Unmatched
  returns are real refunds, mostly for purchases made before the data starts.

### D1.7 Exact duplicate lines are kept and counted
- **Why:** They sit inside the same invoice, so they do not change order counts or recency,
  and nothing shows they are errors. Removing them could delete real purchases.

### D1.8 Bulk lines are flagged per line; the customer flag waits for Phase 2
- **Decision:** `is_bulk_line` = at least 500 units, about the 99.9th percentile of line
  quantity. `DATA_QUALITY.md` lists likely wholesale customers for information only.
- **Alternatives:** One customer-level flag from all dates.
- **Why:** A flag built from all dates uses data after the cutoff (rule 1). Phase 2 builds
  the customer flag from lines before each cutoff.

### D1.9 Excel cached as Parquet, keyed on the file and the loading code
- **Decision:** The cache key is a SHA-256 of the raw file bytes, the sheet list and the
  source of the loading function. Any change rebuilds the cache.
- **Why:** Reading the Excel file takes about 30 seconds. A key on the code as well as the
  file means a loader fix can never be hidden by a stale cache.

### D1.10 Outputs and repository layout
- **Decision:** Clean data goes to `data/clean/` (gitignored); `data/processed/` is left for
  the current app. Report tables go to `reports/` and are committed. The four notebooks
  moved to `notebooks/archive/` unchanged; `app.py` stays at the root until Phase 7 because
  moving it would break the live deployment.
- **Linting:** `ruff check .` excludes `app.py` and `notebooks/`, which are replaced later.

### D1.11 Dependencies
- **Decision:** `pyproject.toml` declares the package with minimum versions.
  `requirements-dev.txt` pins the exact tools (openpyxl, pyyaml, pytest, ruff) on top of
  `requirements.txt`. CI installs `requirements-dev.txt`, then `pip install -e .`.
- **Why:** The app on Streamlit Cloud still reads `requirements.txt` alone, so it does not
  need the pipeline's packages.

## Phase 2 and 3: features, segments, churn model

Built together at the author's request (overrides the one-phase rule for these two phases).
All numbers are in `reports/churn_metrics.json` and `reports/churn_*.csv`; none are typed here.

### D2.1 Feature population and window
- Decision: at each cutoff, include customers with a purchase in the 180 days before it, and
  measure every feature inside that window. An order is a purchase invoice. Returns never
  count as an order, reset recency or make a customer retained.
- Alternatives: all customers ever seen (adds long-gone customers that are trivially "churned").
- Why: the retailer only targets customers who are still plausibly active.

### D2.2 Gaps between orders
- Decision: gaps are measured between distinct purchase days. Customers with one purchase day
  get the median gap of repeat customers in the same window.
- Alternatives: gaps between invoices (several same-day invoices give gaps of 0, which make
  recency/gap explode); leaving one-order customers missing.
- Why: a stable, finite recency/gap for everyone, using only that cutoff's data.

### D2.3 Average order value and return rate use gross purchases
- Decision: average order value = purchase value / orders; return rate = returned value /
  purchase value. Net spend (floored at 0) is a separate feature.
- Why: net spend can be 0, which would make both ratios meaningless.

### D2.4 Segments
- Decision: rule-based, first match wins, thresholds in `config.yaml`. "Top 25% spend" is
  measured among customers at the same cutoff.
- Why: transparent and stable; every customer gets exactly one segment (tested).

### D3.1 Time-based evaluation
- Decision: monthly cutoffs on the 1st. Train 2010-06 to 2010-12, validate 2011-03 to 2011-06,
  refit on 2010-06 to 2011-06, test once on 2011-09-01. The code raises if any stage's 90-day
  outcome window ends after the next stage starts, if a feature window starts before the data,
  or if a label window ends after the data.
- Alternatives: random customer split (forbidden: leaks the future).

### D3.2 Model choice
- Decision: logistic regression on log1p features (standardised), unless the best of 3
  HistGradientBoosting settings beats it on pooled validation PR-AUC by 0.01 or more. No class
  weights. Baselines: base rate, recency alone, recency/gap alone.
- Result: **logistic regression chosen** (boosting did not beat it by the margin; see
  `selection` in `reports/churn_metrics.json`). Fixed before the test cutoff was scored and
  not changed afterwards.
- Why: similar accuracy, easier to explain and to check.

### D3.3 Intervals and importance
- Decision: 95% intervals from 1,000 bootstrap draws of customers (a customer drawn brings all
  their cutoff rows). Feature importance = drop in test PR-AUC when one feature is shuffled;
  reporting only, no choices depend on it.

### D3.4 Model file
- Decision: save to `artifacts/churn_model.joblib`, rebuilt by the pipeline and gitignored.
- Why: the existing `models/` folder belongs to the current app and is not touched.

### D3.5 Follow-up (no retraining)
- Segment "At risk" renamed "Slowing regulars": it means 3+ orders but nothing for over 60
  days, which is a description, not a model prediction.
- Added a paired customer-bootstrap interval for the test PR-AUC difference (logistic minus
  recency) and segment churn per stage (`reports/segment_churn.csv`).
- **Seasonal over-prediction.** Churn at the September cutoffs is lower than at the cutoffs the
  model learned from: 0.380 at 2010-09-01 and 0.393 at 2011-09-01 (`reports/churn_cutoffs.csv`),
  because their 90-day outcome windows cover the autumn peak. The model has no month feature,
  so at the test cutoff it predicts more churn than happens. Ranking (PR-AUC, ROC-AUC) is
  unaffected; probabilities should not be read as calibrated in autumn. Possible fix later:
  a month or season feature, or recalibrating on the same month of the previous year.

## Phase 4 and 5: 90-day value and targeting

### D4.1 90-day value, not lifetime value
- Decision: predict spend in the next 90 days. expected_spend = (1 - churn probability) x
  spend if they buy. Spend-if-buy models: ridge on log1p spend with Duan smearing, and
  Poisson HistGradientBoosting, default settings, trained on customers who bought.
  Validation uses churn probabilities from the churn model fitted on training cutoffs only.
- Choice: lowest validation MAE with actual and predicted capped at the training 99th
  percentile; the simplest option within 2% of the best wins (order: last 90 days spend,
  180-day spend / 2, ridge, boosting).
- Result: **the baseline "last 90 days spend" won** and is used (`reports/value_metrics.json`).
  Neither model beat it. Its value is used as "spend if they buy" in targeting.

### D5.1 Targeting metric and strategies
- Metric: revenue at risk covered = previous-180-day net spend (floored at 0) of contacted
  customers who churned / the same for all customers who churned. It measures whether the list
  finds the money that is about to leave; it does not measure the effect of contacting.
- Strategies at 300 contacts per cutoff: model (churn probability x spend if they buy), random,
  longest inactive, biggest spenders, churn probability only, churn probability x 180-day spend.
  All are reported on validation and once on test (`reports/targeting_*.csv`).
- Result: "churn probability x 180-day spend" covered the most on validation (0.319 vs 0.172
  for the planned model score; `reports/targeting_validation.csv`).
- **Decision (author): the target list uses churn probability x 180-day spend**, chosen on
  validation. `value_at_risk_90d` stays in `reports/target_list.csv` for information only.
- Caveat: the metric itself weights churners by their previous-180-day spend, so a score that
  multiplies by the same 180-day spend is favoured by construction. The comparison shows the
  score finds that money best; it does not show that 180-day spend predicts future value
  better (Phase 4 found last-90-days spend the better 90-day value predictor).

### D5.2 Experiment
- A/B test of 150 contacted vs 150 held out, primary metric 90-day purchase rate.
  The smallest detectable effect is computed in code (`reports/experiment.json`,
  `docs/EXPERIMENT.md`).

## XGBoost challenger and K-Means

### D6.1 XGBoost is a challenger, logistic regression stays
- Decision: same features and training cutoffs, no class weights. Random search over 30
  settings (fixed seed; learning rate and reg_lambda drawn on a log scale), scored on the
  2011-03 and 2011-04 cutoffs. The best setting is compared with logistic regression on the
  2011-05 and 2011-06 cutoffs with a paired customer-bootstrap interval. XGBoost would be used
  only if it won by 0.01 PR-AUC or more.
- Result: it did not reach the margin and its interval includes zero
  (`reports/xgb_comparison.json`), so **logistic regression stays; XGBoost is reported as the
  challenger**. Train vs validation PR-AUC is in `reports/xgb_overfitting.csv`.
- The test period was scored once afterwards, labelled "second look at the test period",
  for reporting only. It did not affect the choice.
- Why logistic regression: similar accuracy, simpler to explain and check. The target list,
  its backtest and `docs/EXPERIMENT.md` are unchanged.

### D6.2 K-Means is supporting analysis; the dashboard keeps the RFM rules
- Decision: log1p and standardise recency, orders and 180-day spend, fitted on the training
  cutoffs. k = 3 to 7. Stability = mean pairwise adjusted Rand index over 20 single-start
  seeds. Rule: highest silhouette among k with stability >= 0.90 (`reports/kmeans.json`).
- Clusters are named in code from their training averages (recency tier, order tier, spend
  above or below the overall average), never by cluster ID.
- Comparison with the RFM rules (`reports/kmeans_vs_rfm.csv`, `kmeans_rfm_crosstab.csv`):
  K-Means mostly reproduces the RFM split (Champions vs the frequent cluster, Dormant vs the
  lapsed one-off cluster) but merges Loyal and Slowing regulars into one cluster, which hides
  the difference in churn between them.
- Why RFM rules for the dashboard: fixed thresholds that a marketer can read and that do not
  move when the model is refitted.

## Phase 6: SQL analysis and Tableau exports

### D7.1 DuckDB over the clean Parquet
- Decision: DuckDB in memory, one `.sql` file per question in `sql/`, shared views in
  `00_views.sql`. `sql/run_queries.py` runs after the pipeline and reads
  `data/clean/transactions.parquet` and `data/clean/customer_scores.parquet`.
- Why: real SQL that runs anywhere with no server; the pipeline stays the single source of
  segments and churn probabilities (query 3 and `dim_customer` reuse them, never re-derive).
- The pipeline now saves scores for every active customer (`customer_scores.parquet`); the
  target list is its top 300, unchanged.

### D7.2 Definitions
- An order is a purchase invoice; revenue is net of returns. Monthly and cohort queries drop
  the last, incomplete month; other totals use all the data. Repeat orders must be on a later
  day than the first order (a same-day second invoice is usually a split basket).
- Findings in `sql/README.md` are generated from the query results, so no number is typed.

### D7.3 Tableau exports
- `exports/tableau/` (gitignored): fact_sales (one row per line, signed revenue), dim_customer,
  dim_product (most common description per code), dim_date (every day). The runner fails if a
  key is missing or duplicated, if a sale has no matching dimension row, or if fact revenue does
  not match the pipeline total.
