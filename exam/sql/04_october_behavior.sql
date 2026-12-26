-- Вопрос 2. Доля вернувшихся и октябрьская выручка на клиента.
-- Знаменатель обоих показателей — все клиенты сегмента, включая не вернувшихся.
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
FROM dm.customer_segments s
WHERE s.as_of = DATE '2026-10-01'
GROUP BY s.segment_id
ORDER BY s.segment_id;
