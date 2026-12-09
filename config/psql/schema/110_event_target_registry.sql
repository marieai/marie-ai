-- Target definitions belong to the runtime control plane. Each rule pins the
-- resolved registration ID and spec digest in its scheduler delivery snapshot.
CREATE UNIQUE INDEX IF NOT EXISTS event_target_tenant_owner
    ON marie_runtime.tenant(id, organization_id);
CREATE TABLE IF NOT EXISTS marie_runtime.event_target_registration (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL REFERENCES marie_runtime.organization(id) ON DELETE CASCADE,
    legacy_use_scope jsonb,
    alias text NOT NULL CHECK (length(alias) BETWEEN 1 AND 128),
    spec jsonb NOT NULL CHECK (jsonb_typeof(spec) = 'object'
        AND spec ? 'type' AND spec->>'type' IN ('job','dag','agent','human_review','log','http','grpc')
        AND NOT (spec ?| ARRAY['organization_id','tenant_id','workspace_id','enabled'])),
    binding_digest text NOT NULL CHECK (binding_digest ~ '^[0-9a-f]{64}$'),
    managed_by text NOT NULL CHECK (managed_by IN ('operator','tenant','organization')),
    signing_ciphertext bytea,
    CHECK ((spec->>'type'='http')=(signing_ciphertext IS NOT NULL)),
    enabled boolean NOT NULL DEFAULT true,
    revision bigint NOT NULL DEFAULT 1,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
-- Keep private destinations at their original IDs. Their restrictions are also
-- the authenticated context of retained signing keys and historical pins.
ALTER TABLE marie_runtime.event_target_registration ADD COLUMN IF NOT EXISTS legacy_use_scope jsonb;
DO $$ BEGIN
    IF EXISTS (SELECT FROM pg_attribute WHERE attrelid='marie_runtime.event_target_registration'::regclass
               AND attname='tenant_id' AND NOT attisdropped) THEN
        UPDATE marie_runtime.event_target_registration SET legacy_use_scope=
            jsonb_strip_nulls(jsonb_build_object('tenant_id',tenant_id,'workspace_id',workspace_id));
        ALTER TABLE marie_runtime.event_target_registration DROP COLUMN tenant_id, DROP COLUMN workspace_id;
    END IF;
END $$;
ALTER TABLE marie_runtime.event_target_registration
    DROP CONSTRAINT IF EXISTS event_target_registration_managed_by_check,
    ADD CONSTRAINT event_target_registration_managed_by_check CHECK (managed_by IN ('operator','tenant','organization'));
CREATE UNIQUE INDEX IF NOT EXISTS event_target_org_alias
    ON marie_runtime.event_target_registration(organization_id, alias) WHERE legacy_use_scope IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS event_target_private_alias
    ON marie_runtime.event_target_registration(organization_id, alias, legacy_use_scope) WHERE legacy_use_scope IS NOT NULL;

-- Retain the former tenant FK's deletion behavior for private registrations.
CREATE OR REPLACE FUNCTION marie_runtime.remove_private_event_registrations()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    DELETE FROM marie_runtime.event_target_registration WHERE organization_id=OLD.organization_id
        AND legacy_use_scope->>'tenant_id'=OLD.id::text;
    IF EXISTS (SELECT FROM information_schema.columns WHERE table_schema='marie_runtime'
               AND table_name='event_source_registration' AND column_name='legacy_use_scope') THEN
        DELETE FROM marie_runtime.event_source_registration WHERE organization_id=OLD.organization_id
            AND legacy_use_scope->>'tenant_id'=OLD.id::text;
    END IF;
    RETURN NULL;
END $$;
DROP TRIGGER IF EXISTS remove_private_event_registrations ON marie_runtime.tenant;
CREATE TRIGGER remove_private_event_registrations AFTER DELETE ON marie_runtime.tenant
    FOR EACH ROW EXECUTE FUNCTION marie_runtime.remove_private_event_registrations();
