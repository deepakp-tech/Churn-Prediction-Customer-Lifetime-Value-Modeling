-- Shared views. Input tables loaded by run_queries.py:
--   transactions     clean lines from data/clean/transactions.parquet (one row per line)
--   customer_scores  pipeline scores at the latest date (segment, churn probability, target list)
-- An order is a purchase invoice: returns never count as orders. Revenue is net of returns.

-- Every line with its calendar fields.
CREATE OR REPLACE VIEW lines AS
SELECT
    *,
    CAST(invoice_date AS DATE)                     AS sale_date,
    CAST(date_trunc('month', invoice_date) AS DATE) AS sale_month
FROM transactions;

-- One row per purchase invoice (returns excluded).
CREATE OR REPLACE VIEW orders AS
SELECT
    invoice,
    customer_id,
    MIN(invoice_date)                              AS order_ts,
    CAST(MIN(invoice_date) AS DATE)                AS order_date,
    CAST(date_trunc('month', MIN(invoice_date)) AS DATE) AS order_month,
    SUM(revenue)                                   AS order_value
FROM lines
WHERE NOT is_return
GROUP BY invoice, customer_id;

-- The last month in the data is incomplete (the data ends part-way through December 2011),
-- so monthly and cohort queries use complete months only.
CREATE OR REPLACE VIEW complete_months AS
SELECT DISTINCT sale_month
FROM lines
WHERE sale_month < (SELECT MAX(sale_month) FROM lines);

CREATE OR REPLACE VIEW complete_lines AS
SELECT * FROM lines WHERE sale_month IN (SELECT sale_month FROM complete_months);

CREATE OR REPLACE VIEW complete_orders AS
SELECT * FROM orders WHERE order_month IN (SELECT sale_month FROM complete_months);

-- Net revenue per customer over all the data.
CREATE OR REPLACE VIEW customer_revenue AS
SELECT customer_id, SUM(revenue) AS net_revenue
FROM lines
GROUP BY customer_id;
