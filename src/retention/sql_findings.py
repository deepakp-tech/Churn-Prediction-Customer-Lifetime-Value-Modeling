"""Write sql/README.md: question, finding and business action for each query.

Every number in a finding is read from the query results here, never typed by hand.
Findings describe the data; they do not claim cause.
"""

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from retention.sql_analysis import business_question, query_files


def pounds(x: float) -> str:
    """£ with thousands separators."""
    return f"£{x:,.0f}"


def monthly(d: pd.DataFrame) -> str:
    """Peak month and last 12 complete months against the 12 before."""
    d = d.assign(month=pd.to_datetime(d["month"]))
    peak = d.loc[d["net_revenue"].idxmax()]
    if len(d) < 24:
        return (f"The highest month was {peak['month']:%B %Y} "
                f"({pounds(peak['net_revenue'])}); fewer than 24 complete months, so no "
                f"year-on-year comparison.")
    last12, prev12 = d.tail(12), d.iloc[-24:-12]
    change = last12["net_revenue"].sum() / prev12["net_revenue"].sum() - 1
    autumn = all(
        set(year.nlargest(3, "net_revenue")["month"].dt.month) == {9, 10, 11}
        for year in (last12, prev12)
    )
    text = (f"The highest month was {peak['month']:%B %Y} ({pounds(peak['net_revenue'])}). "
            f"Net revenue in the 12 months to {last12['month'].iloc[-1]:%B %Y} was "
            f"{pounds(last12['net_revenue'].sum())}, {change:+.1%} against the 12 months before.")
    if autumn:
        text += " September to November are the three highest months in both 12-month periods."
    return text


def cohorts(d: pd.DataFrame) -> str:
    """Typical month-1 and month-12 retention of new-customer cohorts."""
    first = d["cohort_month"].min()
    new = d[d["cohort_month"] != first]
    m1 = new[new["months_since_first"] == 1]["retention"].median()
    m12 = new[new["months_since_first"] == 12]["retention"].median()
    first_m1 = d[(d["cohort_month"] == first) & (d["months_since_first"] == 1)]["retention"]
    return (f"For new-customer cohorts, a median of {m1:.0%} order again in the month after "
            f"their first month, and {m12:.0%} order in month 12. The first cohort "
            f"({d['cohort'].iloc[0]}) shows {first_m1.iloc[0]:.0%} at month 1; it also contains "
            f"customers who joined before the data starts, so it is not comparable.")


def segments(d: pd.DataFrame) -> str:
    """Spend concentration by segment."""
    top = d.iloc[0]
    largest = d.loc[d["customers"].idxmax()]
    return (f"{top['segment']} are {top['customer_share']:.0%} of active customers but "
            f"{top['spend_share']:.0%} of their 180-day spend (average "
            f"{pounds(top['avg_spend_180d'])}). The largest group is {largest['segment']} "
            f"({largest['customer_share']:.0%} of customers, average churn probability "
            f"{largest['avg_churn_probability']:.0%}).")


def top_customers(d: pd.DataFrame) -> str:
    """Revenue share of the top tiers."""
    s = d.set_index("top_share")["revenue_share"]
    n = d.set_index("top_share")["customers"]
    return (f"The top 1% of customers ({n[0.01]:,}) bring {s[0.01]:.0%} of net revenue; the top "
            f"10% bring {s[0.10]:.0%} and the top 20% bring {s[0.20]:.0%}.")


def repeat_rate(d: pd.DataFrame) -> str:
    """Repeat rate within 30, 60 and 90 days."""
    if d.empty:
        return "No new customers have a full 90 days of data after their first order."
    r = d.set_index("within_days")["repeat_rate"]
    return (f"Of {d['eligible_customers'].iloc[0]:,} new customers with 90 days of data, "
            f"{r[30]:.0%} order again within 30 days, {r[60]:.0%} within 60 and {r[90]:.0%} "
            f"within 90.")


def returns(d: pd.DataFrame) -> str:
    """Largest returned value and highest return rate in the top 15."""
    if d.empty:
        return "No product has £1,000 or more in sales."
    top = d.iloc[0]
    worst = d.loc[d["return_rate"].idxmax()]
    return (f"{top['description'].title()} has the most returned value "
            f"({pounds(top['returned_value'])}, {top['return_rate']:.0%} of its sales). In this "
            f"top 15, {worst['description'].title()} has the highest return rate "
            f"({worst['return_rate']:.0%} of {pounds(worst['sales'])} sales, from "
            f"{worst['return_invoices']} return invoices).")


def countries(d: pd.DataFrame) -> str:
    """UK against the rest of the world."""
    r = d[d["level"] == "Region"].set_index("area")
    uk, rest = r.loc["United Kingdom"], r.loc["Rest of world"]
    share_customers = uk["customers"] / r["customers"].sum()
    return (f"The UK brings {uk['revenue_share']:.0%} of net revenue from "
            f"{share_customers:.0%} of customers. Orders from the rest of the world are larger "
            f"on average ({pounds(rest['avg_order_value'])} vs {pounds(uk['avg_order_value'])}).")


def gaps(d: pd.DataFrame) -> str:
    """Usual gap between orders."""
    g = d.iloc[0]
    customers = int(g["customers_with_2plus_order_days"])
    return (f"Among {customers:,} customers with orders on 2 or more days, the usual gap "
            f"between orders has a median of "
            f"{g['median_usual_gap_days']:.0f} days (quartiles {g['p25_usual_gap_days']:.0f} and "
            f"{g['p75_usual_gap_days']:.0f}); for {g['share_usual_gap_over_90']:.0%} it is over "
            f"90 days.")


FINDINGS: dict[str, tuple[Callable[[pd.DataFrame], str], str]] = {
    "01_monthly_revenue": (monthly, "Plan stock and contact capacity ahead of the autumn "
                           "peak, and compare each month with the same month last year rather "
                           "than the month before."),
    "02_cohort_retention": (cohorts, "Focus new-customer follow-up on the first months after "
                            "the first order, and track month-1 retention for every cohort."),
    "03_segments": (segments, "Protect the Champions with service and account contact; use "
                    "low-cost reactivation for the large low-spend groups."),
    "04_top_customers": (top_customers, "Give the top 1% named account management, and "
                         "watch them individually for signs of slowing down."),
    "05_repeat_rate": (repeat_rate, "Test a second-order prompt in the first 30-60 days "
                       "after a first order, with a control group, before rolling it out."),
    "06_product_returns": (returns, "Review the listings, photos and packaging of the "
                           "high-return-rate products; first check whether their returns come "
                           "from a few invoices or customers."),
    "07_country": (countries, "Treat large overseas buyers as accounts (few customers, big "
                   "orders) and keep UK retention as the main volume programme."),
    "08_order_gaps": (gaps, "Judge inactivity against each customer's own usual gap: a fixed "
                      "90-day rule calls many normal buyers churned (see "
                      "`reports/label_check.csv`)."),
}


def findings_markdown(results: dict[str, pd.DataFrame], sql_dir: Path) -> str:
    """The README for sql/."""
    parts = [
        "# SQL analysis",
        "",
        "_Generated by `python sql/run_queries.py`. Results are in `reports/sql/`; every "
        "number below is read from them. Findings describe the data and do not claim cause._",
        "",
        "Shared definitions are in `00_views.sql`: an order is a purchase invoice (returns are "
        "never orders) and revenue is net of returns. Monthly and cohort queries leave out the "
        "last, incomplete month (December 2011); other totals use all the data.",
        "",
        "Tableau exports (`exports/tableau/`, gitignored) are built from `sql/exports/`.",
        "",
    ]
    for path in query_files(sql_dir):
        finding, action = FINDINGS[path.stem]
        parts += [f"## {path.stem.replace('_', ' ', 1)}", "",
                  f"- **Question:** {business_question(path)}",
                  f"- **Finding:** {finding(results[path.stem])}",
                  f"- **Action:** {action}",
                  f"- Query: `sql/{path.name}`; result: `reports/sql/{path.stem}.csv`", ""]
    return "\n".join(parts)
