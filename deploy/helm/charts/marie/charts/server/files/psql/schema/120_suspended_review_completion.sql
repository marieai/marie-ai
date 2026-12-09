-- Resume destinations are executable operator registrations, never tenant-managed.
ALTER TABLE marie_runtime.event_target_registration
    DROP CONSTRAINT IF EXISTS event_target_registration_spec_check,
    ADD CONSTRAINT event_target_registration_spec_check CHECK (
        jsonb_typeof(spec) = 'object' AND spec ? 'type'
        AND spec->>'type' IN ('job','dag','agent','human_review','log','http','grpc','messaging','resume')
        AND NOT (spec ?| ARRAY['organization_id','tenant_id','workspace_id','enabled'])
        AND (spec->>'type' <> 'messaging' OR (
            managed_by = 'operator' AND spec ? 'transport'
            AND jsonb_typeof(spec->'transport') = 'string'
            AND (spec->>'transport' IN ('native','rabbitmq','otel','grpc_stream')
                 OR (spec->>'transport'='psql' AND NOT enabled))
        ))
        AND (spec->>'type' <> 'resume' OR (
            managed_by='operator' AND spec ?& ARRAY['queue','fabric_group_id']
            AND jsonb_typeof(spec->'queue')='string' AND length(spec->>'queue')>0
            AND jsonb_typeof(spec->'fabric_group_id')='string' AND length(spec->>'fabric_group_id')>0
        ))
    );

-- A verified final review commits its own occurrence in the Studio transaction.
-- Only the trigger derives the envelope and owner from the stored review evidence.
CREATE OR REPLACE FUNCTION {schema}.publish_event_review_completion()
RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    decision jsonb;
    event jsonb;
    depth integer;
    org uuid;
    tenant uuid;
    source_tenant uuid;
    workspace uuid;
    uri text;
    digest bytea;
    receipt {schema}.event_bus_receipt%ROWTYPE;
    original jsonb;
BEGIN
    decision := {schema}.event_review_decision(NEW.id);
    IF decision IS NULL THEN RETURN NEW; END IF;
    depth := COALESCE((decision#>>'{origin,mariedepth}')::integer,0)+1;
    IF depth>16 THEN RETURN NEW; END IF;
    org := (decision->>'organization_id')::uuid;
    tenant := (decision->>'tenant_id')::uuid;
    workspace := (decision->>'workspace_id')::uuid;
    IF workspace = '00000000-0000-0000-0000-000000000000' THEN
        RAISE EXCEPTION 'Workspace binding must be non-nil' USING ERRCODE='42501';
    END IF;
    uri := decision->>'completion_source';
    source_tenant := NULLIF(split_part(uri,':',5),'')::uuid;
    event := jsonb_build_object(
        'specversion','1.0','type','ai.marie.review.completed.v1','id',NEW.id::text,
        'source',uri,
        'subject','review/' || NEW.id::text,'datacontenttype','application/json','mariedepth',depth,
        'causationid',decision#>>'{origin,id}','causationsource',decision#>>'{origin,source}',
        'correlationid',COALESCE(decision#>>'{origin,correlationid}',NEW.id::text),
        'data',jsonb_build_object('review_id',NEW.id,'decision',decision->'decision',
            'binding',decision->'binding','document_id',decision->'document_id','document_revision',decision->'document_revision')
    );
    IF decision->'data' ? 'suspension_id' THEN
        event := jsonb_set(event, '{data}', event->'data' || jsonb_build_object(
            'suspension_id',decision#>'{data,suspension_id}'));
        IF decision->'data' ? 'generation' THEN
            event := jsonb_set(event,'{data,generation}',decision#>'{data,generation}');
        END IF;
    END IF;
    -- Match the tenant publisher's top-level null normalization.
    SELECT jsonb_object_agg(key,value) INTO event FROM jsonb_each(event) WHERE value <> 'null'::jsonb;
    -- The review already belongs to an admitted delivery. Record its decision
    -- under the rule gate even during suspension; claims require an active tenant.
    PERFORM pg_advisory_xact_lock_shared(hashtextextended('event-rule:' || org::text,0));
    IF tenant IS NOT NULL THEN
        PERFORM 1 FROM marie_runtime.tenant t WHERE t.organization_id=org AND t.id=tenant
            AND t.status IN ('active','suspended') FOR SHARE;
        IF NOT FOUND THEN
            RAISE EXCEPTION 'Review tenant unavailable' USING ERRCODE='42501';
        END IF;
    END IF;
    INSERT INTO {schema}.event_bus_source(source_digest,source,organization_id,tenant_id)
        VALUES (sha256(convert_to(uri,'UTF8')),uri,org,source_tenant) ON CONFLICT (source_digest) DO NOTHING;
    IF NOT EXISTS (SELECT FROM {schema}.event_bus_source s WHERE s.source_digest=sha256(convert_to(uri,'UTF8'))
        AND s.source=(uri COLLATE "C") AND s.organization_id=org AND s.tenant_id IS NOT DISTINCT FROM source_tenant
        AND s.producer_kind='unclassified') THEN
        RAISE EXCEPTION 'Review source is bound to another owner or producer' USING ERRCODE='42501';
    END IF;
    digest := sha256(convert_to(uri,'UTF8') || decode('00','hex') || convert_to(NEW.id::text,'UTF8'));
    SELECT r.* INTO receipt FROM {schema}.event_bus_receipt r
        WHERE r.bus='default' AND r.organization_id=org AND r.tenant_id IS NOT DISTINCT FROM tenant AND r.identity_digest=digest;
    IF FOUND THEN
        SELECT e.payload INTO STRICT original FROM {schema}.event_bus_lookup(org,tenant,receipt.event_id) e;
        -- Early review receipts omitted the binding. Preserve their original
        -- occurrence only when the rest of its envelope matches exactly.
        original := '{"datacontenttype":"application/json"}'::jsonb || original;
        IF receipt.source <> (uri COLLATE "C") OR receipt.ce_id <> (NEW.id::text COLLATE "C")
            OR receipt.workspace_id IS DISTINCT FROM workspace
            OR original NOT IN (event, event #- '{data,binding}') THEN
            RAISE EXCEPTION 'Conflicting review completion occurrence' USING ERRCODE='23505';
        END IF;
        RETURN NEW;
    END IF;
    INSERT INTO {schema}.event_log(bus,organization_id,tenant_id,workspace_id,source,payload,received_at)
        VALUES ('default',org,tenant,workspace,uri,event,clock_timestamp())
        RETURNING event_id,event_log_id INTO receipt.event_id,receipt.event_log_id;
    INSERT INTO {schema}.event_bus_receipt(bus,organization_id,tenant_id,workspace_id,source,ce_id,identity_digest,event_id,event_log_id)
        VALUES ('default',org,tenant,workspace,uri,NEW.id::text,digest,receipt.event_id,receipt.event_log_id);
    INSERT INTO {schema}.event_bus_pending(event_log_id) VALUES (receipt.event_log_id);
    PERFORM pg_notify('event_bus','{}');
    RETURN NEW;
END
$$;
