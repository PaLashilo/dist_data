-- Два аналитических отчёта одной гранулярности результата: район старта x тариф.
-- Меняется только фильтр. Подстановка таблицы делает три физических варианта.
-- Узкий фильтр: неделя 6–12 января 2025 (конец 13 января не входит) и район 3.
-- Широкий фильтр: первый квартал 2025, [2025-01-01, 2025-04-01), все районы.

-- QUERY narrow
SELECT
    t.zone_id,
    z.zone_name,
    t.tariff_id,
    tf.tariff_name,
    COUNT(*)::bigint AS trips_cnt,
    SUM(t.revenue_rub) AS revenue_rub,
    ROUND(AVG(t.duration_min)::numeric, 2) AS avg_duration_min,
    ROUND(AVG(t.distance_km)::numeric, 2) AS avg_distance_km,
    SUM(t.overage_flag)::bigint AS overage_cnt
FROM mart.__FACT__ AS t
JOIN mart.dim_zone AS z ON z.zone_id = t.zone_id
JOIN mart.dim_tariff AS tf ON tf.tariff_id = t.tariff_id
WHERE t.trip_date >= DATE '2025-01-06'
  AND t.trip_date < DATE '2025-01-13'
  AND t.zone_id = 3
GROUP BY t.zone_id, z.zone_name, t.tariff_id, tf.tariff_name
ORDER BY t.zone_id, t.tariff_id;
-- END QUERY

-- QUERY wide
SELECT
    t.zone_id,
    z.zone_name,
    t.tariff_id,
    tf.tariff_name,
    COUNT(*)::bigint AS trips_cnt,
    SUM(t.revenue_rub) AS revenue_rub,
    ROUND(AVG(t.duration_min)::numeric, 2) AS avg_duration_min,
    ROUND(AVG(t.distance_km)::numeric, 2) AS avg_distance_km,
    SUM(t.overage_flag)::bigint AS overage_cnt
FROM mart.__FACT__ AS t
JOIN mart.dim_zone AS z ON z.zone_id = t.zone_id
JOIN mart.dim_tariff AS tf ON tf.tariff_id = t.tariff_id
WHERE t.trip_date >= DATE '2025-01-01'
  AND t.trip_date < DATE '2025-04-01'
GROUP BY t.zone_id, z.zone_name, t.tariff_id, tf.tariff_name
ORDER BY t.zone_id, t.tariff_id;
-- END QUERY
