# Project: customer retention targeting

## Goal
A UK online retailer can contact 300 customers this month. Which ones put the
most revenue at risk if they leave? Everything in this repo serves that question.

The full plan is in `docs/BUILD_PLAN.md`. Work on ONE phase at a time and stop at
the end of it. Never start the next phase without being asked.

## How to work with me
- I am the author and must be able to defend every choice in an interview.
- Before coding a phase, show a short plan and wait for my approval.
- When there is a real choice to make, give me 2 options, the trade-off and your pick.
- After each phase: run the tests, show real output, then explain what you did in
  plain language and list 3 questions an interviewer could ask about it.
- Add each important decision to `docs/DECISIONS.md`: decision, alternatives, why.
- Commit only when I say so.

## Rules that must never be broken
1. Features use only data BEFORE the cutoff date. Labels use only data from the
   cutoff onwards.
2. There is one `build_features()`. Training and scoring both call it.
3. Never split customers randomly to measure performance. Test on later dates.
4. The test cutoff is used once, after all choices are final. Never tune on it.
5. Every model is compared with a simple baseline. If the baseline wins, say so.
6. Never type a metric by hand. Every number in the README or dashboard comes from
   a file the pipeline writes to `reports/`.
7. If a result looks too good, look for leakage before reporting it.
8. Never change a test or a threshold just to make a result pass.
9. High churn risk does not prove that contacting someone works. Never write
   "revenue saved". Write "revenue at risk covered".

## Conventions
- Python 3.12, `src/` layout, package name `retention`.
- Dates, windows, paths and capacity live in `config.yaml`, never in code.
- Use `pathlib`. The code must run on Windows and on Linux.
- Currency is pounds (£).
- No data-cleaning or modelling logic in notebooks or in the Streamlit app.
- Short functions with docstrings and type hints. No clever code.

## Commands (available once Phase 1 is done)
- Run everything: `python -m retention.pipeline`
- Tests: `pytest -q`
- Lint: `ruff check .`
- Dashboard: `streamlit run app/app.py`
