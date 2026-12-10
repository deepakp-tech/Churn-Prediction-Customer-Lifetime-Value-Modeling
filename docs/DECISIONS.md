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
