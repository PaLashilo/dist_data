-- Проверочный SQL: обе модели среза и размеры сегментов выбранной модели.
-- UNION ALL не размножает строки: у моделей нет segment_id, у сегментов нет метрик.
SELECT
    'model'::text AS row_kind,
    m.as_of,
    m.run_id,
    m.k,
    NULL::integer AS segment_id,
    NULL::integer AS n_customers,
    m.sse,
    m.silhouette,
    m.is_selected
FROM dm.model_metrics m
WHERE m.as_of = DATE '2026-10-01'

UNION ALL

SELECT
    'selected_segment'::text AS row_kind,
    s.as_of,
    s.run_id,
    s.k,
    s.segment_id,
    s.n_customers,
    NULL::double precision AS sse,
    NULL::double precision AS silhouette,
    TRUE AS is_selected
FROM dm.segment_sizes s
JOIN dm.model_metrics m
  ON m.as_of = s.as_of
 AND m.run_id = s.run_id
 AND m.k = s.k
WHERE s.as_of = DATE '2026-10-01'
  AND m.is_selected

ORDER BY row_kind, k, segment_id;
