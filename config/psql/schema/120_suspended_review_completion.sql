-- Resume targets can execute scheduler work and require operator registration.
DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='marie_runtime.event_target_registration'::regclass
                   AND conname='event_target_resume_spec') THEN
        ALTER TABLE marie_runtime.event_target_registration ADD CONSTRAINT event_target_resume_spec
            CHECK (spec->>'type' <> 'resume' OR (
                managed_by='operator' AND spec ?& ARRAY['queue','fabric_group_id']
                AND jsonb_typeof(spec->'queue')='string' AND length(spec->>'queue')>0
                AND jsonb_typeof(spec->'fabric_group_id')='string' AND length(spec->>'fabric_group_id')>0
            ));
    END IF;
END $$;
