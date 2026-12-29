-- Retirement only. Run through retire-direct-writers.sh after draining the old workers.
-- The publication view has no persistent rows. Leave all stored telemetry intact.
DROP VIEW IF EXISTS marie_agent_ingest.publish;
ALTER USER IF EXISTS marie_agent_traces HOST NONE;
