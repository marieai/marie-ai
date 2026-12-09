-- Authenticated scheduler admission records the owner used for lifecycle events.
ALTER TABLE {schema}.dag
    ADD COLUMN IF NOT EXISTS event_organization_id uuid,
    ADD COLUMN IF NOT EXISTS event_depth integer NOT NULL DEFAULT 0;

-- The caller supplies only an admitted DAG and phase. Ownership and envelope
-- fields come from scheduler state; public publishing retains its own rate limit.
CREATE OR REPLACE FUNCTION {schema}.event_bus_publish_dag_phase(p_dag uuid, phase text)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
    job record;
    uri text;
    envelope jsonb;
BEGIN
    IF phase IS NULL OR phase NOT IN ('accepted','scheduled','started','completed','failed') THEN
        RAISE EXCEPTION 'Invalid scheduler lifecycle phase' USING ERRCODE='22023';
    END IF;
    SELECT event_organization_id AS org,
           COALESCE(NULLIF(submission_name,''),name) AS queue, event_depth AS depth INTO job FROM {schema}.dag
        WHERE id=p_dag AND event_organization_id IS NOT NULL;
    IF NOT FOUND THEN RETURN; END IF;

    -- Serialize with both the organization publish gate and rule edits before
    -- allocating a position. Later phases retain the owner verified at admission.
    PERFORM pg_advisory_xact_lock(hashtextextended('event-rule:' || job.org::text,0));
    PERFORM 1 FROM marie_runtime.organization WHERE id=job.org FOR SHARE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Organization unavailable for job lifecycle' USING ERRCODE='42501';
    END IF;
    uri := 'urn:marie:job:' || job.org::text;
    envelope := jsonb_build_object('specversion','1.0','source',uri,'type',job.queue || '.' || phase,
        'id',p_dag::text || '/' || phase,'subject',p_dag::text,'correlationid',p_dag::text,
        'datacontenttype','application/json','mariedepth',job.depth,'data',jsonb_build_object('job_id',p_dag::text,'status',phase));
    INSERT INTO {schema}.event_bus_source(source,organization_id)
        VALUES (uri,job.org) ON CONFLICT DO NOTHING;
    IF NOT EXISTS (SELECT FROM {schema}.event_bus_source s WHERE s.source=uri AND s.organization_id=job.org
        AND s.producer_kind='unclassified') THEN
        RAISE EXCEPTION 'Lifecycle source is bound to another producer' USING ERRCODE='42501';
    END IF;
    IF (SELECT a.status FROM {schema}.event_bus_append(job.org,envelope,'{}'::jsonb) a)='conflict' THEN
        RAISE EXCEPTION 'Conflicting scheduler lifecycle occurrence' USING ERRCODE='23505';
    END IF;
END $$;
REVOKE ALL ON FUNCTION {schema}.event_bus_publish_dag_phase(uuid,text) FROM PUBLIC;

CREATE INDEX IF NOT EXISTS dag_owned_workflow_name ON {schema}.dag
    (event_organization_id,name,created_on DESC,id) WHERE event_organization_id IS NOT NULL;

-- Studio resolves these subjects within an authorized organization, in both hot and archived history.
CREATE INDEX IF NOT EXISTS event_log_job_subject ON {schema}.event_log
    (organization_id,(payload->>'subject'),received_at,event_log_id)
    WHERE bus='default' AND length(payload->>'subject')=36 AND source LIKE 'urn:marie:job:%';
CREATE INDEX IF NOT EXISTS event_log_workflow_dag ON {schema}.event_log
    (organization_id,(payload->>'producerdagid'),received_at,event_log_id)
    WHERE bus='default' AND length(payload->>'producerdagid')=36;
CREATE INDEX IF NOT EXISTS event_archive_job_subject ON {schema}.event_log_archive
    (organization_id,(payload->>'subject'),received_at,event_log_id)
    WHERE length(payload->>'subject')=36 AND source LIKE 'urn:marie:job:%';
CREATE INDEX IF NOT EXISTS event_archive_workflow_dag ON {schema}.event_log_archive
    (organization_id,(payload->>'producerdagid'),received_at,event_log_id)
    WHERE length(payload->>'producerdagid')=36;
