-- Clone structure and retention only. No application materialized views or rows.
CREATE DATABASE IF NOT EXISTS platform_telemetry;
CREATE TABLE IF NOT EXISTS platform_telemetry.logs AS telemetry.logs;
CREATE TABLE IF NOT EXISTS platform_telemetry.spans AS telemetry.spans;
CREATE TABLE IF NOT EXISTS platform_telemetry.metrics_gauge AS telemetry.metrics_gauge;
CREATE TABLE IF NOT EXISTS platform_telemetry.metrics_sum AS telemetry.metrics_sum;
CREATE TABLE IF NOT EXISTS platform_telemetry.metrics_summary AS telemetry.metrics_summary;
CREATE TABLE IF NOT EXISTS platform_telemetry.metrics_histogram AS telemetry.metrics_histogram;
CREATE TABLE IF NOT EXISTS platform_telemetry.metrics_exponential_histogram AS telemetry.metrics_exponential_histogram;

-- Remove the Step 1 grants on upgrades before enabling the diagnostic route.
CREATE ROLE IF NOT EXISTS marie_collector_public;
REVOKE INSERT ON telemetry.* FROM marie_collector_public;
GRANT INSERT ON platform_telemetry.logs TO marie_collector_public;
REVOKE INSERT ON platform_telemetry.spans FROM marie_collector_public;
GRANT INSERT ON platform_telemetry.metrics_gauge TO marie_collector_public;
GRANT INSERT ON platform_telemetry.metrics_sum TO marie_collector_public;
GRANT INSERT ON platform_telemetry.metrics_summary TO marie_collector_public;
GRANT INSERT ON platform_telemetry.metrics_histogram TO marie_collector_public;
GRANT INSERT ON platform_telemetry.metrics_exponential_histogram TO marie_collector_public;

-- Assign the operator role separately, never to a Studio or HyperDX principal.
CREATE ROLE IF NOT EXISTS marie_platform_reader;
GRANT SELECT ON platform_telemetry.* TO marie_platform_reader;
CREATE ROLE IF NOT EXISTS marie_hyperdx_reader;
GRANT SELECT ON telemetry.* TO marie_hyperdx_reader;

-- Studio's existing system queries, annotations and pricing. No raw signal writes.
CREATE ROLE IF NOT EXISTS marie_studio_app;
GRANT SELECT ON telemetry.* TO marie_studio_app;
GRANT dictGet ON telemetry.model_price_dict TO marie_studio_app;
GRANT INSERT ON telemetry.annotations TO marie_studio_app;
GRANT INSERT ON telemetry.model_prices TO marie_studio_app;
GRANT INSERT ON telemetry.model_price_sync_runs TO marie_studio_app;
