-- Target definitions belong to the runtime control plane. Each rule pins the
-- resolved registration ID and spec digest in its scheduler delivery snapshot.
CREATE TABLE IF NOT EXISTS marie_runtime.event_target_registration (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL REFERENCES marie_runtime.organization(id) ON DELETE CASCADE,
    alias text NOT NULL CHECK (length(alias) BETWEEN 1 AND 128),
    spec jsonb NOT NULL CHECK (jsonb_typeof(spec) = 'object'
        AND spec ? 'type' AND spec->>'type' IN ('job','dag','agent','human_review','log','http','grpc','messaging','resume')
        AND NOT (spec ?| ARRAY['organization_id','enabled'])),
    binding_digest text NOT NULL CHECK (binding_digest ~ '^[0-9a-f]{64}$'),
    managed_by text NOT NULL CHECK (managed_by IN ('operator','organization')),
    signing_ciphertext bytea,
    CHECK ((spec->>'type'='http')=(signing_ciphertext IS NOT NULL)),
    enabled boolean NOT NULL DEFAULT true,
    revision bigint NOT NULL DEFAULT 1,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT event_target_messaging_spec CHECK (spec->>'type' <> 'messaging' OR (
        managed_by='operator' AND spec ? 'transport' AND jsonb_typeof(spec->'transport')='string'
        AND spec->>'transport' IN ('native','rabbitmq','otel','grpc_stream')
    )),
    CONSTRAINT event_target_resume_spec CHECK (spec->>'type' <> 'resume' OR (
        managed_by='operator' AND spec ?& ARRAY['queue','fabric_group_id']
        AND jsonb_typeof(spec->'queue')='string' AND length(spec->>'queue')>0
        AND jsonb_typeof(spec->'fabric_group_id')='string' AND length(spec->>'fabric_group_id')>0
    ))
);
CREATE UNIQUE INDEX IF NOT EXISTS event_target_org_alias
    ON marie_runtime.event_target_registration(organization_id, alias);
