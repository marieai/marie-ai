CREATE OR REPLACE FUNCTION {schema}.event_review_decision(p_review uuid)
RETURNS jsonb LANGUAGE plpgsql STABLE AS $$
DECLARE result jsonb;
BEGIN
    SELECT jsonb_build_object(
        'organization_id', d.organization_id,
        'completion_source', 'urn:marie:review:' || d.organization_id::text,
        'binding', d.target->>'binding', 'decision', response.decision,
        'document_id', d.input->'document_id', 'document_revision', d.input->'document_revision',
        'review_id', request.id, 'data', d.input, 'origin', d.event
    ) INTO result
    FROM marie_runtime.hitl_request AS request
    JOIN {schema}.event_delivery_readable d ON d.id=request.id AND d.target->>'type'='human_review'
        AND d.receipt->>'review_id'=request.id::text
    JOIN marie_runtime.organization_membership member ON member.organization_id=d.organization_id
        AND member.user_id=request.responded_by AND member.status='active'
    JOIN marie_runtime."user" reviewer ON reviewer.id=member.user_id AND reviewer.is_active
    JOIN LATERAL (
        SELECT r.decision, r.user_id FROM marie_runtime.hitl_response r
        WHERE r.request_id=request.id ORDER BY r.id DESC LIMIT 1
    ) response ON response.user_id=request.responded_by AND response.decision=request.response_data->>'decision'
    WHERE request.id=p_review AND request.status='completed' AND response.decision IN ('approve','reject')
        AND request.assigned_user_ids=ARRAY[response.user_id]
        AND request.context_data->>'organization_id'=d.organization_id::text
        AND request.request_payload=d.input;
    RETURN result;
END
$$;
