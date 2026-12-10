-- Business question: How long do customers usually wait between orders? Each customer's usual
-- gap is the median of the days between their distinct order dates; the table shows the
-- quartiles of that usual gap across customers and the share whose usual gap is over 90 days.
WITH order_days AS (
    SELECT DISTINCT customer_id, order_date FROM orders
),
gaps AS (
    SELECT customer_id,
           date_diff('day', LAG(order_date) OVER (PARTITION BY customer_id ORDER BY order_date),
                     order_date) AS gap_days
    FROM order_days
),
usual_gap AS (
    SELECT customer_id, MEDIAN(gap_days) AS usual_gap_days, COUNT(gap_days) AS gaps
    FROM gaps
    WHERE gap_days IS NOT NULL
    GROUP BY customer_id
)
SELECT
    COUNT(*)                                            AS customers_with_2plus_order_days,
    (SELECT COUNT(DISTINCT customer_id) FROM orders)    AS all_customers,
    quantile_cont(usual_gap_days, 0.25)                 AS p25_usual_gap_days,
    quantile_cont(usual_gap_days, 0.50)                 AS median_usual_gap_days,
    quantile_cont(usual_gap_days, 0.75)                 AS p75_usual_gap_days,
    AVG(CASE WHEN usual_gap_days > 90 THEN 1.0 ELSE 0 END) AS share_usual_gap_over_90
FROM usual_gap;
