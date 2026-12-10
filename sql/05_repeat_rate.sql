-- Business question: What share of new customers order again within 30, 60 and 90 days of
-- their first order? Only customers with a full 90 days of data after their first order are
-- included, and the first month's cohort is left out (some of them joined earlier).
-- "Again" means an order on a later day than the first order.
WITH first_order AS (
    SELECT customer_id, MIN(order_ts) AS first_ts, MIN(order_month) AS cohort_month
    FROM orders
    GROUP BY customer_id
),
eligible AS (
    SELECT * FROM first_order
    WHERE first_ts + INTERVAL 90 DAY <= (SELECT MAX(invoice_date) FROM lines)
      AND cohort_month > (SELECT MIN(sale_month) FROM lines)
),
next_order AS (
    SELECT e.customer_id,
           MIN(o.order_ts) FILTER (WHERE CAST(o.order_ts AS DATE) > CAST(e.first_ts AS DATE))
               AS second_ts,
           e.first_ts
    FROM eligible e
    JOIN orders o USING (customer_id)
    GROUP BY e.customer_id, e.first_ts
),
windows AS (SELECT * FROM (VALUES (30), (60), (90)) AS w(days))
SELECT
    w.days                                                     AS within_days,
    COUNT(*)                                                   AS eligible_customers,
    COUNT(*) FILTER (WHERE n.second_ts <= n.first_ts + w.days * INTERVAL 1 DAY)
                                                               AS repeat_customers,
    COUNT(*) FILTER (WHERE n.second_ts <= n.first_ts + w.days * INTERVAL 1 DAY) / COUNT(*)
                                                               AS repeat_rate
FROM windows w
CROSS JOIN next_order n
GROUP BY w.days
ORDER BY w.days;
