-- Keep older registrations readable. Only managed Blackboard publications may start cases.
ALTER TABLE marie_runtime.event_target_registration
    DROP CONSTRAINT IF EXISTS event_target_registration_spec_check,
    ADD CONSTRAINT event_target_registration_spec_check CHECK (
        jsonb_typeof(spec)='object' AND spec ? 'type'
        AND spec->>'type' IN ('job','dag','agent','human_review','log','http','grpc','messaging','resume','blackboard')
        AND NOT (spec ?| ARRAY['organization_id','enabled'])
        AND (spec->>'type'<>'blackboard' OR (managed_by='operator'
            AND spec ?& ARRAY['release_id','fabric_group_id','input_schema'])));
