-- Вопрос 1. Профили сегментов выбранной модели в исходных единицах.
-- Средний чек = SUM(M) / SUM(F): выручка когорты, делённая на число оплаченных заказов.
SELECT
    s.segment_id,
    COUNT(*) AS n_customers,
    ROUND(COUNT(*)::numeric / SUM(COUNT(*)) OVER (), 4) AS share_customers,
    ROUND(AVG(s.r_days)::numeric, 2) AS avg_r_days,
    ROUND(AVG(s.f_orders)::numeric, 2) AS avg_f_orders,
    ROUND(AVG(s.m_rub)::numeric, 2) AS avg_m_rub,
    ROUND(SUM(s.m_rub)::numeric / SUM(s.f_orders)::numeric, 2) AS avg_check_rub
FROM dm.customer_segments s
WHERE s.as_of = DATE '2026-10-01'
GROUP BY s.segment_id
ORDER BY s.segment_id;
