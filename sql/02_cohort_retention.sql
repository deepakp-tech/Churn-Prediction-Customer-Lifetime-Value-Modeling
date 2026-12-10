-- Business question: Of the customers who first ordered in a given month, what share
-- ordered again in each later month? The first month in the data also contains customers
-- who joined earlier, so it is labelled "joined on or before" that month.
WITH first_order AS (
    SELECT customer_id, MIN(order_month) AS cohort_month
    FROM orders
    GROUP BY customer_id
),
cohorts AS (
    SELECT * FROM first_order
    WHERE cohort_month IN (SELECT sale_month FROM complete_months)
),
cohort_size AS (
    SELECT cohort_month, COUNT(*) AS cohort_customers FROM cohorts GROUP BY cohort_month
),
activity AS (
    SELECT DISTINCT c.cohort_month, o.customer_id,
           date_diff('month', c.cohort_month, o.order_month) AS months_since_first
    FROM complete_orders o
    JOIN cohorts c USING (customer_id)
),
counts AS (
    SELECT cohort_month, months_since_first, COUNT(*) AS active_customers
    FROM activity
    GROUP BY cohort_month, months_since_first
)
SELECT
    CASE WHEN c.cohort_month = (SELECT MIN(sale_month) FROM lines)
         THEN 'joined on or before ' || strftime(c.cohort_month, '%B %Y')
         ELSE strftime(c.cohort_month, '%Y-%m') END AS cohort,
    c.cohort_month,
    c.months_since_first,
    s.cohort_customers,
    c.active_customers,
    c.active_customers / s.cohort_customers     AS retention
FROM counts c
JOIN cohort_size s USING (cohort_month)
ORDER BY c.cohort_month, c.months_since_first;
