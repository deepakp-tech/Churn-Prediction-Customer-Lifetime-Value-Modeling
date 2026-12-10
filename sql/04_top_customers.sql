-- Business question: How concentrated is revenue? What share of all net revenue comes from
-- the top 1%, 5%, 10% and 20% of customers?
WITH ranked AS (
    SELECT customer_id, net_revenue,
           ROW_NUMBER() OVER (ORDER BY net_revenue DESC, customer_id) AS position,
           COUNT(*) OVER ()                                           AS all_customers,
           SUM(net_revenue) OVER ()                                   AS all_revenue
    FROM customer_revenue
),
tiers AS (SELECT * FROM (VALUES (0.01), (0.05), (0.10), (0.20)) AS t(top_share))
SELECT
    t.top_share,
    CAST(CEIL(MAX(r.all_customers) * t.top_share) AS INTEGER) AS customers,
    SUM(r.net_revenue)                                         AS net_revenue,
    SUM(r.net_revenue) / MAX(r.all_revenue)                    AS revenue_share
FROM tiers t
JOIN ranked r ON r.position <= CEIL(r.all_customers * t.top_share)
GROUP BY t.top_share
ORDER BY t.top_share;
