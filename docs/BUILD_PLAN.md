# Build plan

Each phase ends with a "Done when" check. Do not continue until it passes.

Target structure:

```
config.yaml
pyproject.toml
src/retention/   data.py  features.py  segments.py  churn.py  value.py
                 evaluate.py  targeting.py  pipeline.py
tests/
sql/
app/app.py
notebooks/       exploration only; the original four go in notebooks/archive/
reports/         metrics and charts written by the pipeline
docs/            BUILD_PLAN.md  DECISIONS.md  DATA_QUALITY.md
data/raw/        gitignored
```

---

## Phase 0 - Repair the current version

- Fix `requirements.txt`. The caps on numpy, scipy and pandas break a fresh install:
  the latest pyarrow needs NumPy 2, and the old shap they force fails on the saved
  XGBoost model. Remove the caps, install in a clean environment, confirm the app
  works, then pin the versions that worked.
- Change $ to £ in the app and README.
- Remove the "[Insert final XGBoost PR-AUC...]" placeholder.
- Leave the models alone. They are replaced later.

**Done when:** a new virtual environment installs, and the dashboard opens with no
errors on all three tabs.

---

## Phase 1 - Data pipeline

Data: UCI "Online Retail II", December 2009 to 9 December 2011, saved by hand as
`data/raw/online_retail_II.xlsx`. It has two sheets.

- Set up the structure above, including `pyproject.toml` and `config.yaml`.
- `data.py` loads both sheets, standardises column names and validates types.
- The two sheets overlap in early December 2010. Remove the overlap explicitly and
  report how many rows it removed. Handle other exact duplicates as a separate
  decision.
- Drop rows with no customer ID. Report the rows and the revenue lost.
- Keep cancellations as returns, so net revenue = purchases - returns. Some returns
  refer to purchases made before the data starts. Count them.
- Remove non-product codes such as postage and bank charges. List every removed code
  with its revenue; do not assume the old list was complete.
- Do NOT trim the top 0.1% of quantity or price. Investigate extremes, remove only
  confirmed errors (for example, a huge order cancelled minutes later), and flag
  likely wholesale customers.
- Write each step's rows, customers and revenue to `docs/DATA_QUALITY.md`.

**Done when:** one command turns the raw file into clean data, running it twice gives
identical output, and tests cover cancellations, duplicates and missing IDs.

---

## Phase 2 - Features, labels and segments

- `build_features(tx, as_of, lookback_days=180)`: one row per customer who purchased
  in the lookback window. It may only see rows before `as_of`.
- `build_labels(tx, as_of, horizon_days=90)`: `churned` = no purchase in the window,
  and `spend_90d` = net spend in the window, floored at 0.
- Features:
  - recency, number of orders, net spend, average order value, number of products
  - median gap between orders, and recency divided by that gap
  - spend and orders in the last 90 days compared with the 90 days before
  - return rate, wholesale flag, UK or not, month of the cutoff
- Decide how to handle one-order customers, who have no gap. Record the decision.
- `segments.py`: rule-based RFM segments with thresholds in `config.yaml`. Check that
  each name matches its customers: nobody who bought last week is "At Risk".

**Done when:** a test adds fake transactions after `as_of` and proves no feature
changes, and the same function works for any date.

---

## Phase 3 - Churn model

Date plan:

| Use | Cutoff dates (first of month) |
|---|---|
| Train | 2010-06 to 2010-12 |
| Validate: choose model, tune, calibrate | 2011-03 to 2011-06 |
| Final refit | 2010-06 to 2011-06 |
| Test, once | 2011-09-01, outcome to the end of November 2011 |

The gaps are deliberate: each training outcome window must finish before the next
stage begins. Assert this in code.

- Baselines: base rate, recency only, and recency divided by usual gap.
- Models: logistic regression on log features, then one gradient-boosted model.
  Prefer the simpler one unless the other is clearly better.
- No class weighting. Churn is not rare here and weighting distorts probabilities.
- Report PR-AUC, ROC-AUC, Brier score and a calibration plot. The same customer
  appears at several cutoffs, so bootstrap confidence intervals by customer.
- Explain the model with coefficients or SHAP.
- Check errors by segment and by wholesale or retail.

The test period is the pre-Christmas peak, so fewer customers will churn than in
most training windows. Discuss how that affects calibration.

**Done when:** `reports/churn_metrics.json` holds every model and baseline with
confidence intervals, and I can say in one sentence whether the model beats recency.

---

## Phase 4 - Customer value

The old LTV model is wrong: its dropout parameters collapsed to zero, so it assumes
nobody ever leaves. Replace it.

- Predict 90-day net spend IF the customer buys (log target or Tweedie), using the
  same cutoffs as Phase 3. If modelling log spend, correct the bias when converting
  back to pounds.
- Baselines: spend in the last 90 days, and average order value x usual orders per
  90 days.
- Expected spend = (1 - churn probability) x predicted spend if they buy.
- Report MAE, total predicted against total actual, and a chart of actual spend by
  predicted decile. Report with and without wholesale customers: a few dominate.
- If a baseline wins, use the baseline and say so.
- Call it "90-day value", not "lifetime value".

**Done when:** `reports/value_metrics.json` compares the model with both baselines on
the test cutoff.

---

## Phase 5 - The decision

- `value_at_risk = churn probability x predicted spend if they buy`.
- Rank customers and take the top 300 (from `config.yaml`).
- Backtest at the test cutoff. "Revenue at risk covered" = the previous 180 days'
  spend of the customers we picked who really churned, divided by the same figure for
  all customers who really churned.
- Compare with random choice, longest-inactive first, and biggest spenders first.
- Chart the result for 50 to 1,000 contacts.
- Write `docs/EXPERIMENT.md`: an A/B test to learn whether contacting people works,
  with the hypothesis, control group, metric, and the sample size needed. State
  plainly if 300 customers is too few.

**Done when:** I can say "contacting 300 customers covers X% of revenue at risk,
against Y% for the best simple rule".

---

## Phase 6 - Analyst layer

- `sql/`: 8 to 10 DuckDB queries with a comment stating each business question:
  monthly revenue and growth, cohort retention, RFM segments, top-customer share of
  revenue, repeat purchase rate, return rate by product, revenue by country, average
  days between orders, customers who lapsed this quarter. Use CTEs and window functions.
- Exclude the incomplete December 2011 month from cohort results, and label the first
  month's cohort as "joined on or before December 2009".
- Check that SQL totals equal pandas totals in a test.
- Export tables for Power BI to `reports/powerbi/`: a sales fact table, and customer,
  product and date tables.
- I will build the Power BI report by hand.

**Done when:** every query runs, totals match, and each has a one-line finding.

---

## Phase 7 - Dashboard, README and automation

- `app/app.py`, reading only pipeline outputs, with three pages:
  1. Overview: 4 KPIs, revenue trend, cohort heatmap
  2. Target list: contact-count slider, ranked customers, CSV download
  3. Customer: risk, value, top reasons in plain English
- GitHub Actions: ruff and pytest on every push, using a small synthetic dataset.
- README, readable in 60 seconds: one-sentence result, screenshot, live link, problem,
  approach, results table with baselines, limitations, how to run.
- Link to `DECISIONS.md` and `EXPERIMENT.md`.

**Done when:** the tests pass on GitHub, the live app works, and someone who has never
seen the project can explain it after one minute.

---

## Phase 8 - Hostile review

Act as a senior data scientist who wants to reject this candidate. Do not edit files.
Look for leakage, test-set reuse, misleading claims, numbers in the README that do not
match `reports/`, dead code and unclear writing. Rank the findings by severity. I will
choose what to fix.
