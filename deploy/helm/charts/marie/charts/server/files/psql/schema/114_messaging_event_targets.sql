-- Retain old registration identities for delivery history. They can no longer send.
UPDATE marie_runtime.event_target_registration SET enabled=false, revision=revision+1, updated_at=now()
WHERE enabled AND spec->>'type'='messaging' AND spec->>'transport'='psql';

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
