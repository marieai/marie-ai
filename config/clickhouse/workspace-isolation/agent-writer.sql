-- Run as the telemetry table owner after creating the dedicated writer.
-- The definer maintains span indexes without granting the worker SELECT.
CREATE DATABASE IF NOT EXISTS marie_agent_ingest;
CREATE TABLE IF NOT EXISTS marie_agent_ingest.spans AS telemetry.spans ENGINE = Null;
CREATE MATERIALIZED VIEW IF NOT EXISTS marie_agent_ingest.publish TO telemetry.spans
DEFINER = CURRENT_USER SQL SECURITY DEFINER AS SELECT * FROM marie_agent_ingest.spans;
GRANT INSERT ON marie_agent_ingest.spans TO marie_agent_traces;
