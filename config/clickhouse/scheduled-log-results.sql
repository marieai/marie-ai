-- Operator-only output. Do not grant this database to source readers.
CREATE DATABASE IF NOT EXISTS pipeline_results;
CREATE TABLE IF NOT EXISTS pipeline_results.log_windows (
    organization_id UUID,
    pipeline String,
    revision FixedString(64),
    scheduled_ms Int64,
    delivery_id FixedString(64),
    service_name String,
    severity_text String,
    attributes Map(String, String)
) ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMM(fromUnixTimestamp64Milli(scheduled_ms))
ORDER BY (organization_id, pipeline, revision, scheduled_ms, delivery_id)
TTL toDateTime(fromUnixTimestamp64Milli(scheduled_ms)) + INTERVAL 30 DAY;

CREATE VIEW IF NOT EXISTS pipeline_results.current_log_windows SQL SECURITY INVOKER
AS SELECT * FROM pipeline_results.log_windows FINAL;
