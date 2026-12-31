-- Run as the schema owner after schema.sql. Only the shared Collector and Vector
-- can publish to these non-persistent inputs. Public OTLP never uses these views.
-- Incomplete claims fail the destination's valid_verified_scope constraint.
-- A missing workspace key differs from an explicit organization-only empty value.
CREATE DATABASE IF NOT EXISTS marie_scoped_ingest;

CREATE TABLE IF NOT EXISTS marie_scoped_ingest.spans AS telemetry.spans ENGINE = Null;
CREATE MATERIALIZED VIEW IF NOT EXISTS marie_scoped_ingest.publish_spans TO telemetry.spans
DEFINER = CURRENT_USER SQL SECURITY DEFINER AS
SELECT * REPLACE (
    if(mapContains(ResourceAttributes, 'marie.workspace_id')
       AND ResourceAttributes['marie.identity_state'] = 'verified'
       AND ResourceAttributes['marie.identity_version'] = '1',
       ResourceAttributes['marie.organization_id'], '') AS organization_id,
    ResourceAttributes['marie.workspace_id'] AS workspace_id,
    'verified' AS identity_state,
    toUInt8(1) AS identity_version
) FROM marie_scoped_ingest.spans;
REVOKE INSERT ON marie_scoped_ingest.spans FROM otel_scoped;

CREATE TABLE IF NOT EXISTS marie_scoped_ingest.logs AS telemetry.logs ENGINE = Null;
CREATE MATERIALIZED VIEW IF NOT EXISTS marie_scoped_ingest.publish_logs TO telemetry.logs
DEFINER = CURRENT_USER SQL SECURITY DEFINER AS
SELECT * REPLACE (
    if(mapContains(ResourceAttributes, 'marie.workspace_id')
       AND ResourceAttributes['marie.identity_state'] = 'verified'
       AND ResourceAttributes['marie.identity_version'] = '1',
       ResourceAttributes['marie.organization_id'], '') AS organization_id,
    ResourceAttributes['marie.workspace_id'] AS workspace_id,
    'verified' AS identity_state,
    toUInt8(1) AS identity_version
) FROM marie_scoped_ingest.logs;
GRANT INSERT ON marie_scoped_ingest.logs TO otel_scoped;

CREATE TABLE IF NOT EXISTS marie_scoped_ingest.metrics_gauge AS telemetry.metrics_gauge ENGINE = Null;
CREATE MATERIALIZED VIEW IF NOT EXISTS marie_scoped_ingest.publish_metrics_gauge TO telemetry.metrics_gauge
DEFINER = CURRENT_USER SQL SECURITY DEFINER AS
SELECT * REPLACE (
    if(mapContains(ResourceAttributes, 'marie.workspace_id')
       AND ResourceAttributes['marie.identity_state'] = 'verified'
       AND ResourceAttributes['marie.identity_version'] = '1',
       ResourceAttributes['marie.organization_id'], '') AS organization_id,
    ResourceAttributes['marie.workspace_id'] AS workspace_id,
    'verified' AS identity_state,
    toUInt8(1) AS identity_version
) FROM marie_scoped_ingest.metrics_gauge;
GRANT INSERT ON marie_scoped_ingest.metrics_gauge TO otel_scoped;

CREATE TABLE IF NOT EXISTS marie_scoped_ingest.metrics_sum AS telemetry.metrics_sum ENGINE = Null;
CREATE MATERIALIZED VIEW IF NOT EXISTS marie_scoped_ingest.publish_metrics_sum TO telemetry.metrics_sum
DEFINER = CURRENT_USER SQL SECURITY DEFINER AS
SELECT * REPLACE (
    if(mapContains(ResourceAttributes, 'marie.workspace_id')
       AND ResourceAttributes['marie.identity_state'] = 'verified'
       AND ResourceAttributes['marie.identity_version'] = '1',
       ResourceAttributes['marie.organization_id'], '') AS organization_id,
    ResourceAttributes['marie.workspace_id'] AS workspace_id,
    'verified' AS identity_state,
    toUInt8(1) AS identity_version
) FROM marie_scoped_ingest.metrics_sum;
GRANT INSERT ON marie_scoped_ingest.metrics_sum TO otel_scoped;

CREATE TABLE IF NOT EXISTS marie_scoped_ingest.metrics_histogram AS telemetry.metrics_histogram ENGINE = Null;
CREATE MATERIALIZED VIEW IF NOT EXISTS marie_scoped_ingest.publish_metrics_histogram TO telemetry.metrics_histogram
DEFINER = CURRENT_USER SQL SECURITY DEFINER AS
SELECT * REPLACE (
    if(mapContains(ResourceAttributes, 'marie.workspace_id')
       AND ResourceAttributes['marie.identity_state'] = 'verified'
       AND ResourceAttributes['marie.identity_version'] = '1',
       ResourceAttributes['marie.organization_id'], '') AS organization_id,
    ResourceAttributes['marie.workspace_id'] AS workspace_id,
    'verified' AS identity_state,
    toUInt8(1) AS identity_version
) FROM marie_scoped_ingest.metrics_histogram;
GRANT INSERT ON marie_scoped_ingest.metrics_histogram TO otel_scoped;

CREATE TABLE IF NOT EXISTS marie_scoped_ingest.metrics_exponential_histogram AS telemetry.metrics_exponential_histogram ENGINE = Null;
CREATE MATERIALIZED VIEW IF NOT EXISTS marie_scoped_ingest.publish_metrics_exponential_histogram TO telemetry.metrics_exponential_histogram
DEFINER = CURRENT_USER SQL SECURITY DEFINER AS
SELECT * REPLACE (
    if(mapContains(ResourceAttributes, 'marie.workspace_id')
       AND ResourceAttributes['marie.identity_state'] = 'verified'
       AND ResourceAttributes['marie.identity_version'] = '1',
       ResourceAttributes['marie.organization_id'], '') AS organization_id,
    ResourceAttributes['marie.workspace_id'] AS workspace_id,
    'verified' AS identity_state,
    toUInt8(1) AS identity_version
) FROM marie_scoped_ingest.metrics_exponential_histogram;
GRANT INSERT ON marie_scoped_ingest.metrics_exponential_histogram TO otel_scoped;

CREATE TABLE IF NOT EXISTS marie_scoped_ingest.metrics_summary AS telemetry.metrics_summary ENGINE = Null;
CREATE MATERIALIZED VIEW IF NOT EXISTS marie_scoped_ingest.publish_metrics_summary TO telemetry.metrics_summary
DEFINER = CURRENT_USER SQL SECURITY DEFINER AS
SELECT * REPLACE (
    if(mapContains(ResourceAttributes, 'marie.workspace_id')
       AND ResourceAttributes['marie.identity_state'] = 'verified'
       AND ResourceAttributes['marie.identity_version'] = '1',
       ResourceAttributes['marie.organization_id'], '') AS organization_id,
    ResourceAttributes['marie.workspace_id'] AS workspace_id,
    'verified' AS identity_state,
    toUInt8(1) AS identity_version
) FROM marie_scoped_ingest.metrics_summary;
GRANT INSERT ON marie_scoped_ingest.metrics_summary TO otel_scoped;
