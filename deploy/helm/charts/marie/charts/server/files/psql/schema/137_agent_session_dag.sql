-- Existing standalone runs retain their original IDs. New interactive turns
-- share one organization-owned DAG and settle independently by job ID.
ALTER TABLE {schema}.dag
    ADD COLUMN IF NOT EXISTS agent_session_id uuid,
    ADD COLUMN IF NOT EXISTS agent_turn_job_id uuid;

CREATE UNIQUE INDEX IF NOT EXISTS dag_agent_session_idx
    ON {schema}.dag (event_organization_id, agent_session_id)
    WHERE agent_session_id IS NOT NULL;

-- Correlate phases by DAG, deduplicate by turn. Workflow events are unchanged.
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
           COALESCE(NULLIF(submission_name,''),name) AS queue, event_depth AS depth,
           agent_turn_job_id AS turn_job INTO job FROM {schema}.dag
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
        'id',COALESCE(job.turn_job,p_dag)::text || '/' || phase,'subject',p_dag::text,'correlationid',p_dag::text,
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

-- A delayed terminal notification must not evict a later turn already admitted
-- on the same scheduler. Only session notifications need the turn number.
CREATE OR REPLACE FUNCTION {schema}.notify_dag_state_change() RETURNS trigger AS $$
DECLARE
    payload jsonb;
BEGIN
    IF TG_OP = 'DELETE' THEN
        payload := jsonb_build_object('dag_id', OLD.id, 'op', TG_OP);
    ELSIF NEW.state IS DISTINCT FROM OLD.state THEN
        payload := jsonb_build_object('dag_id', NEW.id, 'state', NEW.state, 'op', TG_OP);
        IF NEW.agent_session_id IS NOT NULL THEN
            payload := payload || jsonb_build_object('agent_turn_number', NEW.task_count);
        END IF;
    ELSE
        RETURN NULL;
    END IF;
    PERFORM pg_notify('dag_state_changed', payload::text);
    RETURN NULL;
END;
$$ LANGUAGE plpgsql;
