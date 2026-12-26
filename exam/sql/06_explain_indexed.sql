-- Вариант B SQL-эксперимента: тот же ответ с материализованного снимка
-- dm.customer_segments_pub и покрывающего индекса idx_segments_pub_slice.
SELECT
    s.segment_id,
    COUNT(*) AS n_customers,
    COUNT(*) FILTER (WHERE s.oct_orders > 0) AS n_returned,
    ROUND(
        COUNT(*) FILTER (WHERE s.oct_orders > 0)::numeric / COUNT(*)::numeric,
        4
    ) AS return_share,
    SUM(s.oct_revenue_rub) AS oct_revenue_rub,
    ROUND(SUM(s.oct_revenue_rub)::numeric / COUNT(*)::numeric, 2) AS oct_revenue_per_customer
FROM dm.customer_segments_pub s
WHERE s.as_of = DATE '2026-10-01'
GROUP BY s.segment_id
ORDER BY s.segment_id;
