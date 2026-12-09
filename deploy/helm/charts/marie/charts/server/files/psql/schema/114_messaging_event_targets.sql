DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='marie_runtime.event_target_registration'::regclass
                   AND conname='event_target_messaging_spec') THEN
        ALTER TABLE marie_runtime.event_target_registration ADD CONSTRAINT event_target_messaging_spec
            CHECK (spec->>'type' <> 'messaging' OR (
                managed_by='operator' AND spec ? 'transport' AND jsonb_typeof(spec->'transport')='string'
                AND spec->>'transport' IN ('native','rabbitmq','otel','grpc_stream')
            ));
    END IF;
END $$;
