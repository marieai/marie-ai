-- Expose scheduler data to the workflow reader through read-only views.
CREATE SCHEMA IF NOT EXISTS marie_runtime;

CREATE OR REPLACE VIEW marie_runtime.workflow_dags AS
SELECT id AS dag_id, name, state, planner, priority, created_on,
       project_id, ref_type, ref_id
FROM marie_scheduler.dag;

CREATE OR REPLACE VIEW marie_runtime.workflow_jobs AS
SELECT j.id AS job_id, j.name AS queue_name, j.dag_id, j.state::text AS state,
       j.priority, d.planner, j.created_on,
       COALESCE(j.data->'metadata', '{}'::jsonb) AS metadata,
       jsd.ref_id, jsd.ref_type, jsd.asset_uri, jsd.layout, jsd.mode
FROM marie_scheduler.job j
JOIN marie_scheduler.dag d ON d.id = j.dag_id
LEFT JOIN marie_scheduler.job_search_document jsd
  ON jsd.job_id = j.id AND jsd.queue_name = j.name;

DO $workflow$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'marie_workflow_reader') THEN
        CREATE ROLE marie_workflow_reader NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
    END IF;
    GRANT USAGE ON SCHEMA marie_runtime TO marie_workflow_reader;
    GRANT SELECT ON marie_runtime.workflow_dags, marie_runtime.workflow_jobs
        TO marie_workflow_reader;
    IF NOT pg_has_role(current_user, 'marie_workflow_reader', 'MEMBER') THEN
        GRANT marie_workflow_reader TO CURRENT_USER;
    END IF;
END;
$workflow$;
