-- Install the projection only on databases where Studio owns the review tables.
-- Creating the functions does not install a trigger or require the Studio schema.
CREATE OR REPLACE FUNCTION {schema}.event_review_decision(p_review uuid)
RETURNS jsonb LANGUAGE plpgsql STABLE AS $$
DECLARE result jsonb;
BEGIN
    SELECT jsonb_build_object(
        'organization_id', d.organization_id, 'tenant_id', d.tenant_id, 'workspace_id', d.workspace_id,
        'completion_source', CASE WHEN d.input ? 'suspension_id'
            THEN replace(d.event->>'source','urn:marie:suspension:','urn:marie:review:')
            ELSE concat_ws(':','urn:marie:review',d.organization_id::text,d.tenant_id::text) END,
        'binding', d.target->>'binding', 'decision', response.decision,
        'document_id', d.input->'document_id', 'document_revision', d.input->'document_revision',
        'review_id', request.id, 'data', d.input, 'origin', d.event
    ) INTO result
    FROM marie_studio.hitl_request AS request
    JOIN {schema}.event_delivery d ON d.id=request.id AND d.target->>'type'='human_review'
        AND d.receipt->>'review_id'=request.id::text
    JOIN marie_studio.organization_membership member ON member.organization_id=d.organization_id
        AND member.user_id=request.responded_by AND member.status='active'
    JOIN LATERAL (
        SELECT r.decision, r.user_id FROM marie_studio.hitl_response r
        WHERE r.request_id=request.id ORDER BY r.id DESC LIMIT 1
    ) response ON response.user_id=request.responded_by AND response.decision=request.response_data->>'decision'
    WHERE request.id=p_review AND request.status='completed' AND response.decision IN ('approve','reject')
        AND request.assigned_user_ids=ARRAY[response.user_id]
        AND request.context_data->>'organization_id'=d.organization_id::text
        AND (request.context_data->>'tenant_id') IS NOT DISTINCT FROM d.tenant_id::text
        AND (request.context_data->>'workspace_id') IS NOT DISTINCT FROM d.workspace_id::text
        AND request.request_payload=d.input;
    RETURN result;
END
$$;

-- A replay of the numbered bundle must keep the native publisher installed by 116.
DO $install_review_publisher$
BEGIN
    IF to_regprocedure('{schema}.publish_event_review_completion()') IS NULL THEN
CREATE OR REPLACE FUNCTION {schema}.publish_event_review_completion()
RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE decision jsonb; event jsonb; receipt text; depth integer;
BEGIN
    decision := {schema}.event_review_decision(NEW.id);
    IF decision IS NULL THEN RETURN NEW; END IF;
    depth := COALESCE((decision#>>'{origin,mariedepth}')::integer,0)+1;
    IF depth>16 THEN RETURN NEW; END IF;
    event := jsonb_build_object(
        'specversion','1.0','type','ai.marie.review.completed.v1','id',NEW.id::text,
        'source','urn:marie:review:' || (decision->>'organization_id') || ':' || (decision->>'tenant_id'),
        'subject','review/' || NEW.id::text,'datacontenttype','application/json','mariedepth',depth,
        'causationid',decision#>>'{origin,id}','causationsource',decision#>>'{origin,source}',
        'correlationid',COALESCE(decision#>>'{origin,correlationid}',NEW.id::text),
        'data',jsonb_build_object('review_id',NEW.id,'decision',decision->'decision',
            'binding',decision->'binding','document_id',decision->'document_id','document_revision',decision->'document_revision')
    );
    SELECT status INTO receipt FROM {schema}.event_bus_publish((decision->>'organization_id')::uuid,
        (decision->>'tenant_id')::uuid, event, (decision->>'workspace_id')::uuid);
    IF receipt NOT IN ('accepted','duplicate') THEN RAISE EXCEPTION 'Review completion publication failed'; END IF;
    RETURN NEW;
END
$$;
    END IF;
END $install_review_publisher$;

CREATE OR REPLACE FUNCTION {schema}.install_event_review_completion()
RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    IF to_regclass('marie_studio.hitl_request') IS NULL OR to_regclass('marie_studio.hitl_response') IS NULL
        OR to_regclass('marie_studio.organization_membership') IS NULL THEN
        RAISE EXCEPTION 'The Studio review and membership tables are required';
    END IF;
    EXECUTE 'CREATE OR REPLACE TRIGGER event_review_completion AFTER UPDATE OF status ON marie_studio.hitl_request
        FOR EACH ROW WHEN (NEW.status=''completed'' AND OLD.status IS DISTINCT FROM NEW.status)
        EXECUTE FUNCTION {schema}.publish_event_review_completion()';
END
$$;
