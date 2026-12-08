-- Target definitions belong to the runtime control plane. Each rule pins the
-- resolved registration ID and spec digest in its scheduler delivery snapshot.
CREATE UNIQUE INDEX IF NOT EXISTS event_target_tenant_owner
    ON marie_runtime.tenant(id, organization_id);
CREATE TABLE IF NOT EXISTS marie_runtime.event_target_registration (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL REFERENCES marie_runtime.organization(id) ON DELETE CASCADE,
    tenant_id uuid NOT NULL,
    workspace_id uuid CHECK (workspace_id IS NULL OR workspace_id <> '00000000-0000-0000-0000-000000000000'),
    alias text NOT NULL CHECK (length(alias) BETWEEN 1 AND 128),
    spec jsonb NOT NULL CHECK (jsonb_typeof(spec) = 'object'
        AND spec ? 'type' AND spec->>'type' IN ('job','dag','agent','human_review','log','http','grpc')
        AND NOT (spec ?| ARRAY['organization_id','tenant_id','workspace_id','enabled'])),
    binding_digest text NOT NULL CHECK (binding_digest ~ '^[0-9a-f]{64}$'),
    managed_by text NOT NULL CHECK (managed_by IN ('operator','tenant')),
    signing_ciphertext bytea,
    CHECK ((spec->>'type'='http')=(signing_ciphertext IS NOT NULL)),
    enabled boolean NOT NULL DEFAULT true,
    revision bigint NOT NULL DEFAULT 1,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id,organization_id) REFERENCES marie_runtime.tenant(id,organization_id) ON DELETE CASCADE ON UPDATE CASCADE
);
CREATE UNIQUE INDEX IF NOT EXISTS event_target_scoped_alias
    ON marie_runtime.event_target_registration(organization_id, tenant_id, alias, COALESCE(workspace_id,'00000000-0000-0000-0000-000000000000'::uuid));
CREATE INDEX IF NOT EXISTS event_target_workspace
    ON marie_runtime.event_target_registration(organization_id,tenant_id,workspace_id) WHERE enabled;
