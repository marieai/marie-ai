-- A verified final review commits its own occurrence in the review transaction.
-- Only the trigger derives the envelope and owner from the stored review evidence.
CREATE OR REPLACE FUNCTION {schema}.publish_event_review_completion()
RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
    decision jsonb;
    event jsonb;
    depth integer;
    org uuid;
    uri text;
    receipt {schema}.event_bus_receipt%ROWTYPE;
    original jsonb;
BEGIN
    IF TG_RELID <> 'marie_runtime.hitl_request'::regclass THEN
        RAISE EXCEPTION 'Invalid review trigger relation' USING ERRCODE='42501';
    END IF;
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
    INSERT INTO {schema}.event_bus_source(source,organization_id)
        VALUES (uri,org) ON CONFLICT DO NOTHING;
    IF NOT EXISTS (SELECT FROM {schema}.event_bus_source s WHERE s.source=uri AND s.organization_id=org
        AND s.producer_kind='unclassified') THEN
        RAISE EXCEPTION 'Review source is bound to another owner or producer' USING ERRCODE='42501';
    END IF;
    SELECT r.* INTO receipt FROM {schema}.event_bus_receipt r
        WHERE r.organization_id=org AND r.source=uri AND r.ce_id=NEW.id::text;
    IF FOUND THEN
        SELECT e.payload INTO STRICT original FROM {schema}.event_bus_lookup(org,receipt.event_id) e;
        original := '{"datacontenttype":"application/json"}'::jsonb || original;
        IF original <> event THEN
            RAISE EXCEPTION 'Conflicting review completion occurrence' USING ERRCODE='23505';
        END IF;
        RETURN NEW;
    END IF;
    INSERT INTO {schema}.event_log(scope,bus,organization_id,source,payload,received_at)
        VALUES ('ORGANIZATION','default',org,uri,event,clock_timestamp())
        RETURNING event_id,event_log_id INTO receipt.event_id,receipt.event_log_id;
    INSERT INTO {schema}.event_bus_receipt(bus,organization_id,source,ce_id,event_id,event_log_id)
        VALUES ('default',org,uri,NEW.id::text,receipt.event_id,receipt.event_log_id);
    INSERT INTO {schema}.event_bus_pending(event_log_id) VALUES (receipt.event_log_id);
    PERFORM pg_notify('event_bus','{}');
    RETURN NEW;
END
$$;

REVOKE ALL ON FUNCTION {schema}.publish_event_review_completion() FROM PUBLIC;
