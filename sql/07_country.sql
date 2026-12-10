-- Business question: Where does revenue come from? Net revenue, customers and average order
-- value by country, and for the UK against the rest of the world.
WITH line_country AS (
    SELECT *, CASE WHEN country = 'United Kingdom' THEN 'United Kingdom'
                   ELSE 'Rest of world' END AS region
    FROM lines
),
order_country AS (
    SELECT o.invoice, o.order_value, MIN(l.country) AS country, MIN(l.region) AS region
    FROM orders o JOIN line_country l USING (invoice)
    GROUP BY o.invoice, o.order_value
),
by_country AS (
    SELECT 'Country' AS level, l.country AS area,
           SUM(l.revenue) AS net_revenue, COUNT(DISTINCT l.customer_id) AS customers
    FROM line_country l GROUP BY l.country
    UNION ALL
    SELECT 'Region', l.region, SUM(l.revenue), COUNT(DISTINCT l.customer_id)
    FROM line_country l GROUP BY l.region
),
aov AS (
    SELECT 'Country' AS level, country AS area, COUNT(*) AS orders,
           AVG(order_value) AS avg_order_value
    FROM order_country GROUP BY country
    UNION ALL
    SELECT 'Region', region, COUNT(*), AVG(order_value) FROM order_country GROUP BY region
)
SELECT
    c.level, c.area, c.net_revenue,
    c.net_revenue / SUM(c.net_revenue) OVER (PARTITION BY c.level) AS revenue_share,
    c.customers, a.orders, a.avg_order_value
FROM by_country c
LEFT JOIN aov a USING (level, area)
ORDER BY c.level DESC, c.net_revenue DESC;
