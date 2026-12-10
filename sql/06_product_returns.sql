-- Business question: Which products lose the most value to returns, and what share of their
-- sales comes back? Only products with at least £1,000 of sales are shown.
WITH product AS (
    SELECT
        stock_code,
        mode(description)                                    AS description,
        SUM(revenue) FILTER (WHERE NOT is_return)            AS sales,
        -COALESCE(SUM(revenue) FILTER (WHERE is_return), 0)  AS returned_value,
        COUNT(DISTINCT invoice) FILTER (WHERE is_return)     AS return_invoices
    FROM lines
    GROUP BY stock_code
)
SELECT
    stock_code, description, sales, returned_value,
    returned_value / sales                                   AS return_rate,
    return_invoices,
    RANK() OVER (ORDER BY returned_value DESC)               AS returned_value_rank
FROM product
WHERE sales >= 1000
ORDER BY returned_value DESC, stock_code
LIMIT 15;
