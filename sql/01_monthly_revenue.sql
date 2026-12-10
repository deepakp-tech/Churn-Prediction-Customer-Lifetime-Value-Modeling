-- Business question: How are net revenue, orders and buying customers moving month by month,
-- and how does each month compare with the month before and the same month last year?
WITH revenue AS (
    SELECT sale_month AS month,
           SUM(revenue) AS net_revenue,
           COUNT(DISTINCT customer_id) FILTER (WHERE NOT is_return) AS customers
    FROM complete_lines
    GROUP BY sale_month
),
order_counts AS (
    SELECT order_month AS month, COUNT(*) AS orders
    FROM complete_orders
    GROUP BY order_month
),
monthly AS (
    SELECT r.month, r.net_revenue, COALESCE(o.orders, 0) AS orders, r.customers
    FROM revenue r LEFT JOIN order_counts o USING (month)
)
SELECT
    m.month,
    m.net_revenue,
    m.orders,
    m.customers,
    m.net_revenue / NULLIF(prev.net_revenue, 0) - 1      AS mom_growth,
    m.net_revenue / NULLIF(last_year.net_revenue, 0) - 1 AS yoy_growth
FROM monthly m
LEFT JOIN monthly prev      ON prev.month = m.month - INTERVAL 1 MONTH
LEFT JOIN monthly last_year ON last_year.month = m.month - INTERVAL 12 MONTH
ORDER BY m.month;
