-- A verified final review commits its own occurrence in the Studio transaction.
-- Only the trigger derives the envelope and owner from the stored review evidence.
CREATE OR REPLACE FUNCTION {schema}.publish_event_review_completion()
RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    decision jsonb;
    event jsonb;
    depth integer;
    org uuid;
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
    uri := decision->>'completion_source';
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
    END IF;
    -- Match the publisher's top-level null normalization.
    SELECT jsonb_object_agg(key,value) INTO event FROM jsonb_each(event) WHERE value <> 'null'::jsonb;
    -- Completion belongs to an admitted delivery and bypasses the public publish quota.
    PERFORM pg_advisory_xact_lock_shared(hashtextextended('event-rule:' || org::text,0));
    PERFORM 1 FROM marie_runtime.organization WHERE id=org FOR SHARE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Review organization unavailable' USING ERRCODE='42501';
    END IF;
    INSERT INTO {schema}.event_bus_source(source_digest,source,organization_id)
        VALUES (sha256(convert_to(uri,'UTF8')),uri,org) ON CONFLICT (source_digest) DO NOTHING;
    IF NOT EXISTS (SELECT FROM {schema}.event_bus_source s WHERE s.source_digest=sha256(convert_to(uri,'UTF8'))
        AND s.source=(uri COLLATE "C") AND s.organization_id=org
        AND s.producer_kind='unclassified') THEN
        RAISE EXCEPTION 'Review source is bound to another owner or producer' USING ERRCODE='42501';
    END IF;
    digest := sha256(convert_to(uri,'UTF8') || decode('00','hex') || convert_to(NEW.id::text,'UTF8'));
    SELECT r.* INTO receipt FROM {schema}.event_bus_receipt r
        WHERE r.bus='default' AND r.organization_id=org AND r.identity_digest=digest;
    IF FOUND THEN
        SELECT e.payload INTO STRICT original FROM {schema}.event_bus_lookup(org,receipt.event_id) e;
        original := '{"datacontenttype":"application/json"}'::jsonb || original;
        IF receipt.source <> (uri COLLATE "C") OR receipt.ce_id <> (NEW.id::text COLLATE "C")
            OR original <> event THEN
            RAISE EXCEPTION 'Conflicting review completion occurrence' USING ERRCODE='23505';
        END IF;
        RETURN NEW;
    END IF;
    INSERT INTO {schema}.event_log(scope,bus,organization_id,source,payload,received_at)
        VALUES ('ORGANIZATION','default',org,uri,event,clock_timestamp())
        RETURNING event_id,event_log_id INTO receipt.event_id,receipt.event_log_id;
    INSERT INTO {schema}.event_bus_receipt(bus,organization_id,source,ce_id,identity_digest,event_id,event_log_id)
        VALUES ('default',org,uri,NEW.id::text,digest,receipt.event_id,receipt.event_log_id);
    INSERT INTO {schema}.event_bus_pending(event_log_id) VALUES (receipt.event_log_id);
    PERFORM pg_notify('event_bus','{}');
    RETURN NEW;
END
$$;
