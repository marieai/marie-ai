-- Only authenticated scheduler admission writes these columns. Old submissions
-- have no verifiable ownership and cannot produce tenant lifecycle occurrences.
ALTER TABLE {schema}.dag
    ADD COLUMN IF NOT EXISTS event_organization_id uuid,
    ADD COLUMN IF NOT EXISTS event_tenant_id uuid,
    ADD COLUMN IF NOT EXISTS event_workspace_id uuid,
    ADD COLUMN IF NOT EXISTS event_depth integer NOT NULL DEFAULT 0;

CREATE OR REPLACE FUNCTION {schema}.is_job_event_source(source text)
RETURNS boolean LANGUAGE sql IMMUTABLE STRICT AS $$
    SELECT source ~ '^urn:marie:job(:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}){1,2}$'
$$;

DO $$
DECLARE historical_uri text;
        previous_guard boolean;
BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint
        WHERE conrelid='{schema}.event_bus_source'::regclass
          AND conname='event_bus_organization_job_source_owner') THEN
        LOCK TABLE {schema}.event_bus_source IN SHARE ROW EXCLUSIVE MODE;
        SELECT EXISTS (SELECT FROM pg_constraint WHERE conrelid='{schema}.event_bus_source'::regclass
            AND conname='event_bus_canonical_job_source_owner') INTO previous_guard;
        SELECT source INTO historical_uri FROM {schema}.event_bus_source
            WHERE {schema}.is_job_event_source(source)
              AND (NOT previous_guard OR source <> concat_ws(':','urn:marie:job',organization_id::text,tenant_id::text)
                   OR tenant_id IS NULL OR producer_kind <> 'unclassified')
            LIMIT 1;
        IF FOUND THEN
            RAISE EXCEPTION 'A historical event producer already owns scheduler lifecycle URI %', historical_uri
                USING ERRCODE='23514', HINT='Resolve the historical source identity before enabling scheduler lifecycle publication.';
        END IF;
        ALTER TABLE {schema}.event_bus_source DROP CONSTRAINT IF EXISTS event_bus_job_source_owner;
        ALTER TABLE {schema}.event_bus_source DROP CONSTRAINT IF EXISTS event_bus_canonical_job_source_owner;
        ALTER TABLE {schema}.event_bus_source ADD CONSTRAINT event_bus_organization_job_source_owner
            CHECK (NOT {schema}.is_job_event_source(source) OR
                   (producer_kind='unclassified'
                    AND source=concat_ws(':','urn:marie:job',organization_id::text,tenant_id::text)));
    END IF;
END $$;

-- The caller supplies only an admitted DAG and phase. Ownership and envelope
-- fields come from scheduler state; public publishing retains its own rate limit.
CREATE OR REPLACE FUNCTION {schema}.event_bus_publish_dag_phase(p_dag uuid, phase text)
RETURNS void LANGUAGE plpgsql AS $$
DECLARE
    job record;
    uri text;
    envelope jsonb;
    digest bytea;
    original record;
    stored record;
BEGIN
    IF phase IS NULL OR phase NOT IN ('accepted','scheduled','started','completed','failed') THEN
        RAISE EXCEPTION 'Invalid scheduler lifecycle phase' USING ERRCODE='22023';
    END IF;
    SELECT event_organization_id AS org, event_tenant_id AS tenant, event_workspace_id AS workspace,
           COALESCE(NULLIF(submission_name,''),name) AS queue, event_depth AS depth INTO job FROM {schema}.dag
        WHERE id=p_dag AND event_organization_id IS NOT NULL;
    IF NOT FOUND THEN RETURN; END IF;

    -- Serialize with both the shared tenant publish gate and rule edits before
    -- allocating a position. Later phases retain the owner verified at admission.
    PERFORM pg_advisory_xact_lock(hashtextextended('event-rule:' || job.org::text,0));
    PERFORM 1 FROM marie_runtime.organization WHERE id=job.org FOR SHARE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Organization unavailable for job lifecycle' USING ERRCODE='42501';
    END IF;
    IF job.tenant IS NOT NULL AND phase IN ('accepted','scheduled') THEN
        PERFORM 1 FROM marie_runtime.tenant WHERE organization_id=job.org AND id=job.tenant AND status='active' FOR SHARE;
        IF NOT FOUND THEN
            RAISE EXCEPTION 'An active organization and tenant binding is required' USING ERRCODE='42501';
        END IF;
    END IF;

    uri := concat_ws(':','urn:marie:job',job.org::text,job.tenant::text);
    envelope := jsonb_build_object('specversion','1.0','source',uri,'type',job.queue || '.' || phase,
        'id',p_dag::text || '/' || phase,'subject',p_dag::text,'correlationid',p_dag::text,
        'datacontenttype','application/json','mariedepth',job.depth,'data',jsonb_build_object('job_id',p_dag::text,'status',phase));
    digest := sha256(convert_to(uri,'UTF8') || decode('00','hex') || convert_to(envelope->>'id','UTF8'));
    SELECT e.payload,e.workspace_id INTO original FROM {schema}.event_bus_receipt r
        JOIN {schema}.event_bus_readable e USING(event_log_id)
        WHERE r.bus='default' AND r.organization_id=job.org AND r.tenant_id IS NOT DISTINCT FROM job.tenant AND r.identity_digest=digest;
    IF FOUND THEN
        IF original.payload<>envelope OR original.workspace_id IS DISTINCT FROM job.workspace THEN
            RAISE EXCEPTION 'Conflicting scheduler lifecycle occurrence' USING ERRCODE='23505';
        END IF;
        RETURN;
    END IF;
    INSERT INTO {schema}.event_bus_source(source_digest,source,organization_id,tenant_id)
        VALUES (sha256(convert_to(uri,'UTF8')),uri,job.org,job.tenant) ON CONFLICT DO NOTHING;
    IF NOT EXISTS (SELECT FROM {schema}.event_bus_source s WHERE s.source_digest=sha256(convert_to(uri,'UTF8'))
        AND s.source=uri AND s.organization_id=job.org AND s.tenant_id IS NOT DISTINCT FROM job.tenant
        AND s.producer_kind='unclassified') THEN
        RAISE EXCEPTION 'Lifecycle source is bound to another producer' USING ERRCODE='42501';
    END IF;
    INSERT INTO {schema}.event_log(bus,organization_id,tenant_id,workspace_id,source,payload,received_at)
        VALUES ('default',job.org,job.tenant,job.workspace,uri,envelope,clock_timestamp())
        RETURNING event_id,event_log_id INTO stored;
    INSERT INTO {schema}.event_bus_receipt(bus,organization_id,tenant_id,workspace_id,source,ce_id,identity_digest,event_id,event_log_id)
        VALUES ('default',job.org,job.tenant,job.workspace,uri,envelope->>'id',digest,stored.event_id,stored.event_log_id);
    INSERT INTO {schema}.event_bus_pending(event_log_id) VALUES (stored.event_log_id);
    PERFORM pg_notify('event_bus','{}');
END $$;
REVOKE ALL ON FUNCTION {schema}.event_bus_publish_dag_phase(uuid,text) FROM PUBLIC;

CREATE INDEX IF NOT EXISTS dag_owned_workflow_name ON {schema}.dag
    (event_organization_id,name,created_on DESC,id) WHERE event_tenant_id IS NOT NULL;

-- Studio resolves these subjects within an authorized tenant, in both hot and archived history.
CREATE INDEX IF NOT EXISTS event_log_job_subject ON {schema}.event_log
    (organization_id,tenant_id,(payload->>'subject'),received_at,event_log_id)
    WHERE bus='default' AND length(payload->>'subject')=36 AND source LIKE 'urn:marie:job:%';
CREATE INDEX IF NOT EXISTS event_log_workflow_dag ON {schema}.event_log
    (organization_id,tenant_id,(payload->>'producerdagid'),received_at,event_log_id)
    WHERE bus='default' AND length(payload->>'producerdagid')=36;
CREATE INDEX IF NOT EXISTS event_archive_job_subject ON {schema}.event_log_archive
    (organization_id,tenant_id,(payload->>'subject'),received_at,event_log_id)
    WHERE bus='default' AND length(payload->>'subject')=36 AND source LIKE 'urn:marie:job:%';
CREATE INDEX IF NOT EXISTS event_archive_workflow_dag ON {schema}.event_log_archive
    (organization_id,tenant_id,(payload->>'producerdagid'),received_at,event_log_id)
    WHERE bus='default' AND length(payload->>'producerdagid')=36;
