-- A webhook credential reserves the UUID of its one future registration.
-- The shared identity binds ciphertext to organization, direction and endpoint
-- before the endpoint exists and lets registration attach it without a copy.
CREATE TABLE IF NOT EXISTS marie_runtime.event_webhook_secret (
    organization_id uuid NOT NULL REFERENCES marie_runtime.organization(id) ON DELETE CASCADE,
    direction text NOT NULL CHECK (direction IN ('inbound','outbound')),
    id uuid NOT NULL DEFAULT gen_random_uuid(),
    name text NOT NULL CHECK (length(name) BETWEEN 1 AND 128),
    signing_ciphertext bytea NOT NULL,
    signing_version integer NOT NULL DEFAULT 1,
    signing_expires_at timestamptz,
    previous_ciphertext bytea,
    previous_until timestamptz,
    assigned_at timestamptz,
    PRIMARY KEY (organization_id,direction,id),
    UNIQUE (organization_id,direction,name)
);

CREATE TABLE IF NOT EXISTS marie_runtime.event_webhook_key_identity (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    fingerprint text NOT NULL CHECK (fingerprint ~ '^[0-9a-f]{64}$')
);

CREATE TABLE IF NOT EXISTS marie_runtime.event_webhook_secret_history (
    organization_id uuid NOT NULL REFERENCES marie_runtime.organization(id) ON DELETE CASCADE,
    direction text NOT NULL CHECK (direction IN ('inbound','outbound')),
    registration_id uuid NOT NULL,
    version integer NOT NULL,
    action text NOT NULL CHECK (action IN ('created','rotated','expiration_changed','assigned')),
    actor_id uuid,
    changed_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    expires_at timestamptz,
    previous_until timestamptz,
    PRIMARY KEY (organization_id,direction,registration_id,version)
);

CREATE OR REPLACE FUNCTION marie_runtime.protect_event_webhook_metadata()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' AND TG_TABLE_NAME = 'event_webhook_secret_history' THEN
        IF NOT EXISTS (SELECT FROM marie_runtime.organization WHERE id=OLD.organization_id) THEN
            RETURN OLD;
        END IF;
    END IF;
    RAISE EXCEPTION 'Webhook security metadata is immutable' USING ERRCODE='42501';
END $$;
CREATE OR REPLACE TRIGGER protect_webhook_key BEFORE UPDATE OR DELETE ON marie_runtime.event_webhook_key_identity
FOR EACH ROW EXECUTE FUNCTION marie_runtime.protect_event_webhook_metadata();
CREATE OR REPLACE TRIGGER protect_webhook_history BEFORE UPDATE OR DELETE ON marie_runtime.event_webhook_secret_history
FOR EACH ROW EXECUTE FUNCTION marie_runtime.protect_event_webhook_metadata();

-- Both the runtime and Studio write these tables. Use the database clock and
-- cap overlap at the outgoing credential's original expiration.
CREATE OR REPLACE FUNCTION marie_runtime.update_event_webhook_secret()
RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    stamp timestamptz := clock_timestamp();
    grace integer := coalesce(nullif(current_setting('marie.webhook_grace_seconds',true),'')::integer,0);
BEGIN
    IF (NEW.organization_id,NEW.direction,NEW.id,NEW.name) IS DISTINCT FROM
       (OLD.organization_id,OLD.direction,OLD.id,OLD.name) THEN
        RAISE EXCEPTION 'Webhook secret identity is immutable' USING ERRCODE='42501';
    END IF;
    IF OLD.assigned_at IS NOT NULL AND NEW.assigned_at IS DISTINCT FROM OLD.assigned_at THEN
        RAISE EXCEPTION 'Secret already assigned' USING ERRCODE='P0409';
    END IF;
    -- Only this trigger can set the version and overlap fields.
    NEW.signing_version := OLD.signing_version;
    NEW.previous_ciphertext := NULL;
    NEW.previous_until := NULL;
    IF NEW.signing_ciphertext IS DISTINCT FROM OLD.signing_ciphertext THEN
        IF grace > 0 AND OLD.assigned_at IS NOT NULL
            AND (OLD.signing_expires_at IS NULL OR OLD.signing_expires_at > stamp) THEN
            IF OLD.previous_until > stamp OR grace > 604800 THEN
                RAISE EXCEPTION 'Overlapping rotation' USING ERRCODE='P0425';
            END IF;
            NEW.previous_until := least(stamp + make_interval(secs => grace), OLD.signing_expires_at);
            NEW.previous_ciphertext := OLD.signing_ciphertext;
        END IF;
    ELSE
        IF OLD.signing_expires_at <= stamp THEN
            RAISE EXCEPTION 'Rotate expired secret' USING ERRCODE='P0426';
        END IF;
        IF OLD.previous_until > stamp THEN
            NEW.previous_ciphertext := OLD.previous_ciphertext;
            NEW.previous_until := OLD.previous_until;
        END IF;
        IF (NEW.signing_expires_at,NEW.assigned_at) IS NOT DISTINCT FROM (OLD.signing_expires_at,OLD.assigned_at) THEN
            RETURN NEW;
        END IF;
    END IF;
    IF NEW.signing_expires_at <= stamp OR NEW.signing_expires_at <= NEW.previous_until THEN
        RAISE EXCEPTION 'Invalid expiration' USING ERRCODE='P0424';
    END IF;
    NEW.signing_version := OLD.signing_version + 1;
    RETURN NEW;
END $$;

CREATE OR REPLACE FUNCTION marie_runtime.audit_event_webhook_secret()
RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE
    operation text;
BEGIN
    IF TG_OP='INSERT' THEN
        operation := 'created';
    ELSIF NEW.signing_version = OLD.signing_version THEN
        RETURN NULL;
    ELSIF NEW.assigned_at IS DISTINCT FROM OLD.assigned_at THEN operation := 'assigned';
    ELSIF NEW.signing_ciphertext IS DISTINCT FROM OLD.signing_ciphertext THEN operation := 'rotated';
    ELSE operation := 'expiration_changed';
    END IF;
    INSERT INTO marie_runtime.event_webhook_secret_history
        (organization_id,direction,registration_id,version,action,actor_id,expires_at,previous_until)
    VALUES (NEW.organization_id,NEW.direction,NEW.id,NEW.signing_version,operation,
        nullif(current_setting('marie.webhook_actor',true),'')::uuid,NEW.signing_expires_at,NEW.previous_until);
    RETURN NULL;
END $$;

REVOKE ALL ON FUNCTION marie_runtime.audit_event_webhook_secret() FROM PUBLIC;

CREATE OR REPLACE TRIGGER update_webhook_secret BEFORE UPDATE ON marie_runtime.event_webhook_secret
FOR EACH ROW EXECUTE FUNCTION marie_runtime.update_event_webhook_secret();
CREATE OR REPLACE TRIGGER audit_webhook_secret AFTER INSERT OR UPDATE ON marie_runtime.event_webhook_secret
FOR EACH ROW EXECUTE FUNCTION marie_runtime.audit_event_webhook_secret();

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
    signing_direction text GENERATED ALWAYS AS (CASE WHEN spec->>'type'='http' THEN 'outbound' END) STORED,
    CONSTRAINT event_target_signing_secret FOREIGN KEY (organization_id,signing_direction,id)
        REFERENCES marie_runtime.event_webhook_secret(organization_id,direction,id),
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
