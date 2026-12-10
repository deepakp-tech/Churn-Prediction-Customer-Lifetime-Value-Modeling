-- Business question: At the latest date, how many active customers are in each RFM segment,
-- how much did they spend in the last 180 days, and how likely are they to churn?
-- Segments come from the pipeline (customer_scores); the rules are not rewritten here.
WITH totals AS (SELECT SUM(net_spend_180d) AS all_spend, COUNT(*) AS all_customers
                FROM customer_scores)
SELECT
    s.segment,
    COUNT(*)                                AS customers,
    COUNT(*) / t.all_customers              AS customer_share,
    SUM(s.net_spend_180d)                   AS net_spend_180d,
    SUM(s.net_spend_180d) / t.all_spend     AS spend_share,
    AVG(s.net_spend_180d)                   AS avg_spend_180d,
    AVG(s.churn_probability)                AS avg_churn_probability,
    CAST(COUNT(*) FILTER (WHERE s.on_target_list) AS INTEGER) AS on_target_list,
    MIN(s.scored_as_of)                     AS scored_as_of
FROM customer_scores s
CROSS JOIN totals t
GROUP BY s.segment, t.all_customers, t.all_spend
ORDER BY net_spend_180d DESC;
