"""Load the raw Online Retail II file and turn it into clean transactions.

Each cleaning step is a short function. `clean_transactions` runs them in order and
records the rows, customers and revenue each step removes.

Returns stay in the data as negative lines on the date they happened. They are never
moved back to the original order, because that would put future information into
the past.
"""
import hashlib
import inspect
import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

RAW_COLUMNS = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}
LINE_COLUMNS = list(RAW_COLUMNS.values())
OUTPUT_COLUMNS = [
    "invoice", "stock_code", "description", "quantity", "invoice_date", "price", "revenue",
    "customer_id", "country", "is_return", "is_unmatched_return", "is_bulk_line",
    "source_sheet", "source_row",
]
SORT_COLUMNS = ["invoice_date", "invoice", "source_sheet", "source_row"]


class DataValidationError(ValueError):
    """Raised when the data breaks an assumption the cleaning relies on."""


# ---------------------------------------------------------------------------
# Loading and cache
# ---------------------------------------------------------------------------
def read_raw_excel(path: Path, sheets: list[str]) -> pd.DataFrame:
    """Read the given sheets into one frame and record which sheet and row each line came from."""
    frames = []
    for sheet in sheets:
        df = pd.read_excel(path, sheet_name=sheet, dtype={"Invoice": str, "StockCode": str})
        missing = set(RAW_COLUMNS) - set(df.columns)
        if missing:
            raise DataValidationError(f"Sheet {sheet!r} is missing columns: {sorted(missing)}")
        df = df[list(RAW_COLUMNS)].copy()
        # A few descriptions are stored as numbers in Excel. Keep every description as text.
        df["Description"] = df["Description"].map(lambda v: v if pd.isna(v) else str(v))
        df["Description"] = df["Description"].astype("str")
        df["source_sheet"] = sheet
        df["source_row"] = range(len(df))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def loader_fingerprint() -> str:
    """Hash of the loading code, so the cache is rebuilt when that code changes."""
    source = inspect.getsource(read_raw_excel) + repr(RAW_COLUMNS)
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def cache_key(raw_path: Path, sheets: list[str]) -> str:
    """Key that changes when the raw file, the sheet list or the loading code changes."""
    digest = hashlib.sha256()
    with Path(raw_path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    digest.update(json.dumps(sheets).encode("utf-8"))
    digest.update(loader_fingerprint().encode("utf-8"))
    return digest.hexdigest()


def load_raw(raw_path: Path, cache_dir: Path, sheets: list[str]) -> tuple[pd.DataFrame, bool]:
    """Return the raw lines, read from a Parquet cache when it is still valid.

    The second value is True when the cache was used.
    """
    raw_path, cache_dir = Path(raw_path), Path(cache_dir)
    cache_file = cache_dir / f"{raw_path.stem}.parquet"
    key_file = cache_dir / f"{raw_path.stem}.key"
    key = cache_key(raw_path, sheets)
    if cache_file.exists() and key_file.exists() and key_file.read_text().strip() == key:
        return pd.read_parquet(cache_file), True
    raw = read_raw_excel(raw_path, sheets)
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(cache_file, index=False)
    key_file.write_text(key)
    return raw, False


# ---------------------------------------------------------------------------
# Standardise and validate
# ---------------------------------------------------------------------------
def validate_raw_types(df: pd.DataFrame) -> None:
    """Stop if a column has the wrong type or a required value is missing."""
    checks = {
        "invoice": pd.api.types.is_string_dtype,
        "stock_code": pd.api.types.is_string_dtype,
        "description": pd.api.types.is_string_dtype,
        "quantity": pd.api.types.is_integer_dtype,
        "invoice_date": pd.api.types.is_datetime64_any_dtype,
        "price": pd.api.types.is_float_dtype,
        "customer_id": pd.api.types.is_numeric_dtype,
        "country": pd.api.types.is_string_dtype,
    }
    for column, is_ok in checks.items():
        if not is_ok(df[column]):
            raise DataValidationError(f"Column {column!r} has unexpected type {df[column].dtype}")
    required = ["invoice", "stock_code", "quantity", "invoice_date", "price"]
    empty = [c for c in required if df[c].isna().any()]
    if empty:
        raise DataValidationError(f"Missing values in required columns: {empty}")
    ids = df["customer_id"].dropna()
    if not (ids % 1 == 0).all():
        raise DataValidationError("Some customer IDs are not whole numbers")


def standardise(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, strip whitespace, validate types and add line revenue."""
    df = raw.rename(columns=RAW_COLUMNS)
    for column in ["invoice", "stock_code", "description", "country"]:
        df[column] = df[column].str.strip()
    validate_raw_types(df)
    df["customer_id"] = df["customer_id"].astype("Int64")
    df["revenue"] = df["quantity"] * df["price"]
    return df


def normalise_description(descriptions: pd.Series) -> pd.Series:
    """Upper-case descriptions and collapse repeated spaces, for comparison only."""
    return descriptions.str.upper().str.split().str.join(" ")


def uppercase_stock_codes(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Upper-case a code with lower-case letters only when its upper-case twin exists and
    the two share at least one description. Returns the data and a report of every
    lower-case code with the decision taken.
    """
    codes = pd.Series(df["stock_code"].unique())
    lower = sorted(codes[codes != codes.str.upper()])
    known = set(codes)
    relevant = df[df["stock_code"].isin(set(lower) | {c.upper() for c in lower})]
    descriptions = (
        relevant.assign(norm=normalise_description(relevant["description"]))
        .dropna(subset=["norm"])
        .groupby("stock_code")["norm"]
        .agg(lambda s: sorted(set(s)))
    )
    rows, mapping = [], {}
    for code in lower:
        twin = code.upper()
        own = descriptions.get(code, [])
        theirs = descriptions.get(twin, [])
        if twin not in known:
            decision = "kept: no upper-case twin"
        elif not own or not theirs:
            decision = "kept: no description to compare"
        elif set(own) & set(theirs):
            decision = "converted: descriptions match"
            mapping[code] = twin
        else:
            decision = "kept: descriptions differ"
        rows.append({
            "stock_code": code,
            "upper_case_code": twin,
            "rows": int((df["stock_code"] == code).sum()),
            "descriptions": " | ".join(own),
            "twin_descriptions": " | ".join(theirs),
            "decision": decision,
        })
    out = df.assign(stock_code=df["stock_code"].replace(mapping))
    report = pd.DataFrame(rows, columns=[
        "stock_code", "upper_case_code", "rows", "descriptions", "twin_descriptions", "decision",
    ])
    return out, report


# ---------------------------------------------------------------------------
# Cleaning steps
# ---------------------------------------------------------------------------
def line_counts(lines: pd.DataFrame) -> pd.Series:
    """Count identical lines across all eight raw columns (missing values included)."""
    return lines[LINE_COLUMNS].astype(str).value_counts(dropna=False).sort_index()


def remove_sheet_overlap(df: pd.DataFrame, sheets: list[str]) -> pd.DataFrame:
    """Drop the second sheet's copy of the days it shares with the first sheet.

    Stops if the shared rows are not exact copies, so data is never lost silently.
    """
    if len(sheets) < 2:
        return df
    first = df[df["source_sheet"] == sheets[0]]
    second = df[df["source_sheet"] == sheets[1]]
    first_end, second_start = first["invoice_date"].max(), second["invoice_date"].min()
    if second_start > first_end:
        return df
    first_window = first[first["invoice_date"] >= second_start]
    second_window = second[second["invoice_date"] <= first_end]
    if not line_counts(first_window).equals(line_counts(second_window)):
        raise DataValidationError(
            f"Sheets overlap from {second_start} to {first_end} but the rows are not exact copies"
        )
    return df.drop(index=second_window.index)


def drop_missing_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Drop lines with no customer ID: they cannot be linked to a customer."""
    return df[df["customer_id"].notna()]


def is_product_code(codes: pd.Series, pattern: str, extra_codes: list[str]) -> pd.Series:
    """True for stock codes that are real products."""
    return codes.str.fullmatch(pattern) | codes.isin(extra_codes)


def to_pence(revenue: pd.Series) -> pd.Series:
    """Line revenue in whole pence, so equal amounts compare exactly."""
    return (revenue * 100).round().astype("int64")


def find_confirmed_errors(
    df: pd.DataFrame, is_product: pd.Series, min_line_value: float, window_minutes: int
) -> pd.DataFrame:
    """Pair large product purchases with a refund that cancels them soon after.

    A pair needs the same customer, an equal and opposite amount, and a refund within
    `window_minutes` after the purchase. The refund may use any code (often M, Manual).
    Each refund is used once. A refund with the same code is preferred, then the earliest.
    """
    pence = to_pence(df["revenue"])
    purchases = df[is_product & (df["quantity"] > 0) & (df["revenue"] >= min_line_value)]
    purchases = purchases.sort_values(SORT_COLUMNS)
    refunds = df[df["quantity"] < 0]
    by_key: dict[tuple[int, int], list[Any]] = {}
    for idx, customer, amount in zip(
        refunds.index, refunds["customer_id"], pence[refunds.index], strict=True
    ):
        by_key.setdefault((int(customer), int(amount)), []).append(idx)
    window = timedelta(minutes=window_minutes)
    used: set[Any] = set()
    pairs = []
    for p_idx, purchase in purchases.iterrows():
        key = (int(purchase["customer_id"]), -int(pence[p_idx]))
        start, end = purchase["invoice_date"], purchase["invoice_date"] + window
        candidates = [
            r for r in by_key.get(key, [])
            if r not in used and start <= df.at[r, "invoice_date"] <= end
        ]
        if not candidates:
            continue
        candidates.sort(key=lambda r: (
            df.at[r, "stock_code"] != purchase["stock_code"], df.at[r, "invoice_date"], r
        ))
        r_idx = candidates[0]
        used.add(r_idx)
        pairs.append(pair_record(df, p_idx, r_idx))
    return pd.DataFrame(pairs, columns=PAIR_COLUMNS)


PAIR_COLUMNS = [
    "customer_id", "purchase_invoice", "purchase_code", "purchase_description",
    "purchase_quantity", "purchase_date", "purchase_value", "refund_invoice", "refund_code",
    "refund_date", "refund_value", "minutes_apart", "purchase_index", "refund_index",
]


def pair_record(df: pd.DataFrame, p_idx: Any, r_idx: Any) -> dict[str, Any]:
    """One row describing a purchase and the refund that cancels it."""
    p, r = df.loc[p_idx], df.loc[r_idx]
    return {
        "customer_id": int(p["customer_id"]),
        "purchase_invoice": p["invoice"],
        "purchase_code": p["stock_code"],
        "purchase_description": p["description"],
        "purchase_quantity": int(p["quantity"]),
        "purchase_date": p["invoice_date"],
        "purchase_value": round(float(p["revenue"]), 2),
        "refund_invoice": r["invoice"],
        "refund_code": r["stock_code"],
        "refund_date": r["invoice_date"],
        "refund_value": round(float(r["revenue"]), 2),
        "minutes_apart": int((r["invoice_date"] - p["invoice_date"]).total_seconds() // 60),
        "purchase_index": p_idx,
        "refund_index": r_idx,
    }


def review_large_credits(
    df: pd.DataFrame, code: str, min_value: float, pairs: pd.DataFrame
) -> pd.DataFrame:
    """List every credit under `code` of at least `min_value`, with any purchase by the
    same customer of the same amount (any code, any time) that it may refund.
    """
    credits = df[(df["stock_code"] == code) & (df["revenue"] <= -min_value)]
    credits = credits.sort_values(SORT_COLUMNS)
    pence = to_pence(df["revenue"])
    purchases = df[df["quantity"] > 0]
    rows = []
    for idx, credit in credits.iterrows():
        same = purchases[
            (purchases["customer_id"] == credit["customer_id"])
            & (pence[purchases.index] == -pence[idx])
        ]
        minutes = ((credit["invoice_date"] - same["invoice_date"]).dt.total_seconds() // 60)
        matches = [
            f"{inv} {sc} {desc} ({int(m):+d} min)"
            for inv, sc, desc, m in zip(
                same["invoice"], same["stock_code"], same["description"], minutes, strict=True
            )
        ]
        rows.append({
            "credit_invoice": credit["invoice"],
            "customer_id": int(credit["customer_id"]),
            "credit_date": credit["invoice_date"],
            "credit_value": round(float(credit["revenue"]), 2),
            "removed_as_confirmed_error": idx in set(pairs["refund_index"]),
            "equal_amount_purchases": "; ".join(matches) if matches else "none",
        })
    return pd.DataFrame(rows, columns=[
        "credit_invoice", "customer_id", "credit_date", "credit_value",
        "removed_as_confirmed_error", "equal_amount_purchases",
    ])


def remove_non_product_codes(
    df: pd.DataFrame, is_product: pd.Series, non_product_codes: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove lines whose code is a known non-product. Stop on any unknown odd code.

    Returns the remaining lines and a summary of every removed code.
    """
    odd = ~is_product
    unknown = sorted(set(df.loc[odd & ~df["stock_code"].isin(non_product_codes), "stock_code"]))
    if unknown:
        raise DataValidationError(
            f"Unknown non-product stock codes {unknown}: add them to config.yaml "
            "non_product_codes or extra_product_codes"
        )
    removed = df[odd]
    summary = (
        removed.groupby("stock_code")
        .agg(
            description=("description", most_common),
            rows=("invoice", "size"),
            customers=("customer_id", "nunique"),
            revenue=("revenue", "sum"),
        )
        .reset_index()
        .sort_values(["rows", "stock_code"], ascending=[False, True])
    )
    summary["revenue"] = summary["revenue"].round(2)
    return df[~odd], summary


def most_common(values: pd.Series) -> str:
    """Most frequent non-missing value; ties go to the alphabetically first."""
    counts = values.dropna().value_counts()
    if counts.empty:
        return ""
    return str(min(counts[counts == counts.max()].index))


def drop_non_positive_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Drop lines priced at zero or below: they add no revenue but would count as orders."""
    return df[df["price"] > 0]


def exact_duplicate_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Count extra copies of identical lines. They are kept, only reported."""
    extra = df.duplicated(LINE_COLUMNS, keep="first")
    return {
        "extra_copies": int(extra.sum()),
        "revenue": round(float(df.loc[extra, "revenue"].sum()), 2),
        "invoices": int(df.loc[extra, "invoice"].nunique()),
        "customers": int(df.loc[extra, "customer_id"].nunique()),
    }


def flag_unmatched_returns(df: pd.DataFrame) -> pd.Series:
    """True for returns where the customer bought nothing with that code at or before
    the return date, usually because the purchase happened before the data starts.
    """
    first_buy = (
        df[df["quantity"] > 0].groupby(["customer_id", "stock_code"])["invoice_date"].min()
        .rename("first_buy")
    )
    joined = df[["customer_id", "stock_code", "invoice_date"]].join(
        first_buy, on=["customer_id", "stock_code"]
    )
    no_earlier = joined["first_buy"].isna() | (joined["first_buy"] > joined["invoice_date"])
    return (df["quantity"] < 0) & no_earlier


def add_flags(df: pd.DataFrame, bulk_min_quantity: int) -> pd.DataFrame:
    """Add is_return (negative quantity), is_unmatched_return and is_bulk_line."""
    return df.assign(
        is_return=df["quantity"] < 0,
        is_unmatched_return=flag_unmatched_returns(df),
        is_bulk_line=df["quantity"] >= bulk_min_quantity,
    )


def return_sign_checks(df: pd.DataFrame) -> dict[str, int]:
    """Count lines where the C prefix and the sign of the quantity disagree."""
    is_c = df["invoice"].str.startswith("C")
    return {
        "c_invoice_positive_quantity": int((is_c & (df["quantity"] > 0)).sum()),
        "negative_quantity_not_c_invoice": int((~is_c & (df["quantity"] < 0)).sum()),
    }


# ---------------------------------------------------------------------------
# Step log and orchestration
# ---------------------------------------------------------------------------
@dataclass
class CleanResult:
    """Clean lines plus everything needed to report how they were produced."""

    transactions: pd.DataFrame
    steps: pd.DataFrame
    tables: dict[str, pd.DataFrame]
    summary: dict[str, Any]


def customers(df: pd.DataFrame) -> set[int]:
    """Set of customer IDs present in the lines."""
    return set(df["customer_id"].dropna().astype(int))


def step_record(name: str, before: pd.DataFrame, after: pd.DataFrame) -> dict[str, Any]:
    """Rows, customers and revenue removed by one step."""
    lost = customers(before) - customers(after)
    return {
        "step": name,
        "rows_removed": len(before) - len(after),
        "rows_left": len(after),
        "customers_lost": len(lost),
        "customers_left": len(customers(after)),
        "revenue_removed": round(float(before["revenue"].sum() - after["revenue"].sum()), 2),
        "net_revenue_left": round(float(after["revenue"].sum()), 2),
        "lost_ids": sorted(lost),
    }


def sheet_summary(df: pd.DataFrame, sheets: list[str]) -> list[dict[str, Any]]:
    """Rows, date range, customers and revenue of each raw sheet."""
    out = []
    for sheet in sheets:
        part = df[df["source_sheet"] == sheet]
        out.append({
            "sheet": sheet,
            "rows": len(part),
            "first_date": str(part["invoice_date"].min()),
            "last_date": str(part["invoice_date"].max()),
            "customers": len(customers(part)),
            "net_revenue": round(float(part["revenue"].sum()), 2),
        })
    return out


def likely_wholesale_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Customers with at least one bulk line, by bulk revenue. For information only:
    a customer-level flag for modelling must use data before the cutoff (Phase 2).
    """
    buys = df[df["quantity"] > 0]
    bulk = buys[buys["is_bulk_line"]]
    table = (
        buys.groupby("customer_id")
        .agg(country=("country", most_common), lines=("invoice", "size"),
             purchase_revenue=("revenue", "sum"))
        .join(bulk.groupby("customer_id").agg(bulk_lines=("invoice", "size"),
                                               bulk_revenue=("revenue", "sum")), how="inner")
    )
    table["bulk_share"] = (table["bulk_revenue"] / table["purchase_revenue"]).round(3)
    money_columns = ["purchase_revenue", "bulk_revenue"]
    table[money_columns] = table[money_columns].round(2)
    table = table.reset_index().sort_values(
        ["bulk_revenue", "customer_id"], ascending=[False, True]
    )
    return table[["customer_id", "country", "lines", "bulk_lines", "purchase_revenue",
                  "bulk_revenue", "bulk_share"]]


def clean_transactions(raw: pd.DataFrame, config: dict[str, Any]) -> CleanResult:
    """Run every cleaning step in order and record what each one removed."""
    sheets = config["raw"]["sheets"]
    rules = config["cleaning"]

    def product_mask(frame: pd.DataFrame) -> pd.Series:
        return is_product_code(frame["stock_code"], rules["product_code_pattern"],
                               rules["extra_product_codes"])

    loaded = standardise(raw)
    signs_raw = return_sign_checks(loaded)
    loaded, case_report = uppercase_stock_codes(loaded)
    empty = loaded.iloc[0:0]
    steps = [step_record("Loaded (all sheets)", empty, loaded)]
    steps[0]["rows_removed"], steps[0]["revenue_removed"] = 0, 0.0

    no_overlap = remove_sheet_overlap(loaded, sheets)
    steps.append(step_record("Remove sheet overlap", loaded, no_overlap))

    with_id = drop_missing_customers(no_overlap)
    steps.append(step_record("Drop lines with no customer ID", no_overlap, with_id))

    pairs = find_confirmed_errors(with_id, product_mask(with_id),
                                  rules["confirmed_error"]["min_line_value"],
                                  rules["confirmed_error"]["window_minutes"])
    review = review_large_credits(with_id, rules["credit_review"]["code"],
                                  rules["credit_review"]["min_value"], pairs)
    no_errors = with_id.drop(index=list(pairs["purchase_index"]) + list(pairs["refund_index"]))
    steps.append(step_record("Remove confirmed errors", with_id, no_errors))

    products, removed_codes = remove_non_product_codes(
        no_errors, product_mask(no_errors), rules["non_product_codes"])
    steps.append(step_record("Remove non-product codes", no_errors, products))

    priced = drop_non_positive_prices(products)
    steps.append(step_record("Drop zero-price lines", products, priced))

    duplicates = exact_duplicate_stats(priced)
    clean = add_flags(priced, rules["bulk_line_min_quantity"])
    clean = clean.sort_values(SORT_COLUMNS)[OUTPUT_COLUMNS].reset_index(drop=True)

    lost_rows = [{"customer_id": cid, "step": s["step"]} for s in steps for cid in s["lost_ids"]]
    step_table = pd.DataFrame([{k: v for k, v in s.items() if k != "lost_ids"} for s in steps])
    returns = clean[clean["is_return"]]
    unmatched = clean[clean["is_unmatched_return"]]
    summary = {
        "sheets": sheet_summary(loaded, sheets),
        "overlap_rows_removed": steps[1]["rows_removed"],
        "overlap_revenue_removed": steps[1]["revenue_removed"],
        "confirmed_error_pairs": len(pairs),
        "exact_duplicates_kept": duplicates,
        "sign_checks_raw": signs_raw,
        "sign_checks_clean": return_sign_checks(clean),
        "returns": {
            "lines": len(returns),
            "revenue": round(float(returns["revenue"].sum()), 2),
            "customers": int(returns["customer_id"].nunique()),
        },
        "returns_with_no_matching_purchase": {
            "lines": len(unmatched),
            "revenue": round(float(unmatched["revenue"].sum()), 2),
            "customers": int(unmatched["customer_id"].nunique()),
        },
        "bulk_lines": {
            "min_quantity": rules["bulk_line_min_quantity"],
            "lines": int(clean["is_bulk_line"].sum()),
            "customers": int(clean.loc[clean["is_bulk_line"], "customer_id"].nunique()),
        },
        "stock_code_case": case_report["decision"].value_counts().sort_index().to_dict(),
        "customers_removed_completely": len(lost_rows),
        "final": {
            "rows": len(clean),
            "customers": int(clean["customer_id"].nunique()),
            "invoices": int(clean["invoice"].nunique()),
            "first_date": str(clean["invoice_date"].min()),
            "last_date": str(clean["invoice_date"].max()),
            "net_revenue": round(float(clean["revenue"].sum()), 2),
        },
    }
    tables = {
        "data_quality_steps": step_table,
        "stock_code_case": case_report,
        "confirmed_errors": pairs.drop(columns=["purchase_index", "refund_index"]),
        "credit_review": review,
        "removed_codes": removed_codes,
        "customers_removed": pd.DataFrame(lost_rows, columns=["customer_id", "step"]),
        "likely_wholesale_customers": likely_wholesale_customers(clean),
    }
    return CleanResult(transactions=clean, steps=step_table, tables=tables, summary=summary)
