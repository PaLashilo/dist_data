-- Покрывающий индекс для варианта B: ключ среза и сегмента,
-- в INCLUDE лежат поля, которые читает аналитический запрос.
CREATE INDEX IF NOT EXISTS idx_segments_pub_slice
    ON dm.customer_segments_pub (as_of, segment_id)
    INCLUDE (oct_orders, oct_revenue_rub);

ANALYZE dm.customer_segments_pub;
ANALYZE dm.customer_segments_hist;
ANALYZE dm.publication;
