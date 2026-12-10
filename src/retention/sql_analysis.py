"""Run the SQL analysis in sql/ with DuckDB and build the Tableau exports.

The SQL files hold the logic; this module only loads the inputs, runs the files in order,
checks the exports and writes the results.
"""

from pathlib import Path

import duckdb
import pandas as pd

EXPORTS = ["fact_sales", "dim_customer", "dim_product", "dim_date"]
EXPORT_KEYS = {"fact_sales": "sale_id", "dim_customer": "customer_id",
               "dim_product": "stock_code", "dim_date": "date_key"}


def connect(transactions: pd.DataFrame, customer_scores: pd.DataFrame,
            sql_dir: Path) -> duckdb.DuckDBPyConnection:
    """In-memory database with the input tables and the shared views from 00_views.sql."""
    con = duckdb.connect()
    for name, frame in (("transactions", transactions), ("customer_scores", customer_scores)):
        con.register(f"{name}_input", frame)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM {name}_input")
        con.unregister(f"{name}_input")
    con.execute((sql_dir / "00_views.sql").read_text(encoding="utf-8"))
    return con


def query_files(sql_dir: Path) -> list[Path]:
    """Numbered analysis queries, in order, without the views file."""
    return sorted(p for p in sql_dir.glob("[0-9][0-9]_*.sql") if not p.name.startswith("00_"))


def business_question(path: Path) -> str:
    """The question from the comment at the top of a query file."""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("--"):
            break
        lines.append(line.removeprefix("--").strip())
    text = " ".join(lines)
    return text.split("Business question:", 1)[-1].strip()


def run_queries(con: duckdb.DuckDBPyConnection, sql_dir: Path) -> dict[str, pd.DataFrame]:
    """Run every numbered query. Keys are file stems, e.g. '01_monthly_revenue'."""
    return {p.stem: con.execute(p.read_text(encoding="utf-8")).df() for p in query_files(sql_dir)}


def build_exports(con: duckdb.DuckDBPyConnection, sql_dir: Path) -> dict[str, pd.DataFrame]:
    """Run the export queries in sql/exports/ and check keys and links."""
    exports = {name: con.execute((sql_dir / "exports" / f"{name}.sql")
                                 .read_text(encoding="utf-8")).df() for name in EXPORTS}
    check_exports(exports)
    return exports


def check_exports(exports: dict[str, pd.DataFrame]) -> None:
    """Keys are unique and not missing; every sale matches a customer, product and date."""
    for name, key in EXPORT_KEYS.items():
        column = exports[name][key]
        if column.isna().any() or column.duplicated().any():
            raise AssertionError(f"{name}.{key} is missing or not unique")
    sales = exports["fact_sales"]
    for column, dim in (("customer_id", "dim_customer"), ("stock_code", "dim_product"),
                        ("date_key", "dim_date")):
        missing = ~sales[column].isin(exports[dim][column])
        if missing.any():
            raise AssertionError(f"{missing.sum()} sales have no match in {dim}.{column}")


def write_csvs(frames: dict[str, pd.DataFrame], folder: Path) -> list[Path]:
    """One CSV per frame."""
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, frame in frames.items():
        path = folder / f"{name}.csv"
        frame.to_csv(path, index=False, lineterminator="\n", float_format="%.6f")
        written.append(path)
    return written
