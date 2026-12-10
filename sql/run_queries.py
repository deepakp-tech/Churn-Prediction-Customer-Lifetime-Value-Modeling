"""Run the SQL analysis and the Tableau exports.

Usage (after `python -m retention.pipeline`):
    python sql/run_queries.py [--config config.yaml]

Reads data/clean/transactions.parquet and data/clean/customer_scores.parquet, writes
reports/sql/*.csv, sql/README.md and exports/tableau/*.csv.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from retention.config import DEFAULT_CONFIG, load_config
from retention.sql_analysis import build_exports, connect, run_queries, write_csvs
from retention.sql_findings import findings_markdown


def main() -> None:
    """Run every query, write results, exports and the findings README."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    paths = load_config(parser.parse_args().config)["paths"]
    clean = paths["clean_dir"]
    transactions = pd.read_parquet(clean / "transactions.parquet")
    scores = pd.read_parquet(clean / "customer_scores.parquet")

    con = connect(transactions, scores, paths["sql_dir"])
    results = run_queries(con, paths["sql_dir"])
    exports = build_exports(con, paths["sql_dir"])
    written = write_csvs(results, paths["sql_reports"])
    written += write_csvs(exports, paths["tableau_dir"])

    pipeline_total = json.loads((paths["reports_dir"] / "data_quality_summary.json")
                                .read_text(encoding="utf-8"))["final"]["net_revenue"]
    export_total = float(exports["fact_sales"]["revenue"].sum())
    check = {"pipeline_net_revenue": pipeline_total, "fact_sales_net_revenue": export_total,
             "match": abs(pipeline_total - export_total) < 0.01,
             "rows": {name: len(frame) for name, frame in exports.items()}}
    check_path = paths["sql_reports"] / "export_check.json"
    check_path.write_text(json.dumps(check, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths["sql_readme"].write_text(findings_markdown(results, paths["sql_dir"]),
                                   encoding="utf-8")
    for path in [*written, check_path, paths["sql_readme"]]:
        print(f"wrote {path}")
    print(json.dumps(check, indent=2))
    if not check["match"]:
        raise SystemExit("Tableau fact_sales revenue does not match the pipeline")


if __name__ == "__main__":
    main()
