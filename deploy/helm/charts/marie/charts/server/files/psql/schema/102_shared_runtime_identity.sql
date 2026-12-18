DO $$ BEGIN
    CREATE TYPE marie_runtime.organization_membership_role AS ENUM ('owner', 'admin', 'member');
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

DO $$ BEGIN
    CREATE TYPE marie_runtime.organization_membership_status AS ENUM ('active', 'invited', 'suspended');
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

CREATE TABLE IF NOT EXISTS marie_runtime.scope (
    slug VARCHAR(100) PRIMARY KEY,
    display_name VARCHAR(255),
    description TEXT,
    resource VARCHAR(50) NOT NULL,
    operation VARCHAR(50) NOT NULL
);
CREATE INDEX IF NOT EXISTS scope_resource_idx ON marie_runtime.scope(resource);

CREATE TABLE IF NOT EXISTS marie_runtime.role (
    slug VARCHAR(50) PRIMARY KEY,
    display_name VARCHAR(255) NOT NULL,
    description TEXT,
    system_role BOOLEAN NOT NULL DEFAULT false,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE OR REPLACE TRIGGER update_role_updated_at
    BEFORE UPDATE ON marie_runtime.role
    FOR EACH ROW EXECUTE FUNCTION marie_runtime.set_updated_at();

INSERT INTO marie_runtime.role (slug, display_name, description, system_role) VALUES
    ('global:admin', 'Administrator', 'Full system access to all resources and operations', true),
    ('global:editor', 'Editor', 'Can create and edit workflows, jobs, and related resources', true),
    ('global:member', 'Member', 'Read-only access to view resources', true),
    ('global:workflow-editor', 'Workflow Editor', 'Manage workflows and DAGs without credential access', true),
    ('global:deployment-editor', 'Deployment Editor', 'Handle deployments and gateway configuration', true),
    ('global:document-editor', 'Document Editor', 'Manage RAG indexes, storage, and annotator configurations', true)
ON CONFLICT (slug) DO NOTHING;

CREATE TABLE IF NOT EXISTS marie_runtime.role_scope (
    role_slug VARCHAR(50) NOT NULL REFERENCES marie_runtime.role(slug) ON DELETE CASCADE ON UPDATE CASCADE,
    scope_slug VARCHAR(100) NOT NULL REFERENCES marie_runtime.scope(slug) ON DELETE CASCADE ON UPDATE CASCADE,
    PRIMARY KEY (role_slug, scope_slug)
);

CREATE TABLE IF NOT EXISTS marie_runtime."user" (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email VARCHAR(255) NOT NULL UNIQUE,
    password_hash VARCHAR(255),
    first_name VARCHAR(100),
    last_name VARCHAR(100),
    role_slug VARCHAR(50) NOT NULL DEFAULT 'global:member'
        REFERENCES marie_runtime.role(slug) ON DELETE RESTRICT ON UPDATE CASCADE,
    is_active BOOLEAN NOT NULL DEFAULT true,
    email_verified BOOLEAN NOT NULL DEFAULT false,
    last_login_at TIMESTAMPTZ,
    mfa_enabled BOOLEAN NOT NULL DEFAULT false,
    mfa_secret VARCHAR(255),
    mfa_backup_codes JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    active_workspace_id UUID,
    active_organization_id UUID
);
CREATE INDEX IF NOT EXISTS user_email_idx ON marie_runtime."user"(email);
CREATE INDEX IF NOT EXISTS user_role_slug_idx ON marie_runtime."user"(role_slug);
CREATE INDEX IF NOT EXISTS user_is_active_idx ON marie_runtime."user"(is_active);
CREATE OR REPLACE TRIGGER update_user_updated_at
    BEFORE UPDATE ON marie_runtime."user"
    FOR EACH ROW EXECUTE FUNCTION marie_runtime.set_updated_at();

CREATE TABLE IF NOT EXISTS marie_runtime.organization_membership (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id UUID NOT NULL REFERENCES marie_runtime.organization(id) ON DELETE CASCADE ON UPDATE CASCADE,
    user_id UUID NOT NULL REFERENCES marie_runtime."user"(id) ON DELETE CASCADE ON UPDATE CASCADE,
    role marie_runtime.organization_membership_role NOT NULL DEFAULT 'member',
    status marie_runtime.organization_membership_status NOT NULL DEFAULT 'active',
    invited_by_id UUID REFERENCES marie_runtime."user"(id) ON DELETE SET NULL ON UPDATE CASCADE,
    joined_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (organization_id, user_id)
);
CREATE INDEX IF NOT EXISTS organization_membership_organization_id_idx ON marie_runtime.organization_membership(organization_id);
CREATE INDEX IF NOT EXISTS organization_membership_user_id_idx ON marie_runtime.organization_membership(user_id);
CREATE INDEX IF NOT EXISTS organization_membership_status_idx ON marie_runtime.organization_membership(status);
CREATE INDEX IF NOT EXISTS organization_membership_role_idx ON marie_runtime.organization_membership(role);

CREATE TABLE IF NOT EXISTS marie_runtime.external_identity_link (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id UUID NOT NULL REFERENCES marie_runtime.organization(id) ON DELETE CASCADE ON UPDATE CASCADE,
    user_id UUID NOT NULL REFERENCES marie_runtime."user"(id) ON DELETE CASCADE ON UPDATE CASCADE,
    issuer VARCHAR(255) NOT NULL,
    auth_method VARCHAR(50) NOT NULL,
    email VARCHAR(255),
    last_used_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (organization_id, user_id, issuer)
);
CREATE INDEX IF NOT EXISTS external_identity_link_organization_id_idx ON marie_runtime.external_identity_link(organization_id);
CREATE INDEX IF NOT EXISTS external_identity_link_user_id_idx ON marie_runtime.external_identity_link(user_id);
CREATE INDEX IF NOT EXISTS external_identity_link_issuer_idx ON marie_runtime.external_identity_link(issuer);

-- Stable authorization records. Never truncate these when republishing an execution catalog.
CREATE TABLE IF NOT EXISTS marie_runtime.workspace_identity (
    id UUID PRIMARY KEY CHECK (id <> '00000000-0000-0000-0000-000000000000'),
    organization_id UUID NOT NULL REFERENCES marie_runtime.organization(id) ON DELETE CASCADE,
    status TEXT NOT NULL CHECK (status IN ('initializing','active','suspended','archived','error')),
    UNIQUE (organization_id,id)
);

CREATE OR REPLACE FUNCTION marie_runtime.guard_workspace_identity() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.id <> OLD.id OR NEW.organization_id <> OLD.organization_id THEN
        RAISE EXCEPTION 'Workspace identity is immutable' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER guard_workspace_identity BEFORE UPDATE ON marie_runtime.workspace_identity
    FOR EACH ROW EXECUTE FUNCTION marie_runtime.guard_workspace_identity();

CREATE TABLE IF NOT EXISTS marie_runtime.workspace_membership (
    organization_id UUID NOT NULL,
    workspace_id UUID NOT NULL,
    user_id UUID NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin','editor','viewer')),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','suspended')),
    PRIMARY KEY (organization_id,workspace_id,user_id),
    FOREIGN KEY (organization_id,workspace_id) REFERENCES marie_runtime.workspace_identity(organization_id,id) ON DELETE CASCADE,
    FOREIGN KEY (organization_id,user_id) REFERENCES marie_runtime.organization_membership(organization_id,user_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS workspace_membership_user ON marie_runtime.workspace_membership(user_id,organization_id);

-- Returning to the organization requires an explicit workspace grant.
CREATE OR REPLACE FUNCTION marie_runtime.suspend_workspace_memberships() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    UPDATE marie_runtime.workspace_membership SET status='suspended'
    WHERE organization_id=NEW.organization_id AND user_id=NEW.user_id AND status='active';
    RETURN NULL;
END $$;
CREATE OR REPLACE TRIGGER suspend_workspace_memberships
    AFTER UPDATE OF status ON marie_runtime.organization_membership
    FOR EACH ROW WHEN (OLD.status='active' AND NEW.status<>'active')
    EXECUTE FUNCTION marie_runtime.suspend_workspace_memberships();

CREATE TABLE IF NOT EXISTS marie_runtime.workspace_service_principal (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id UUID NOT NULL,
    workspace_id UUID NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','suspended')),
    grants TEXT[] NOT NULL DEFAULT '{}',
    UNIQUE (organization_id,workspace_id,id),
    FOREIGN KEY (organization_id,workspace_id) REFERENCES marie_runtime.workspace_identity(organization_id,id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS marie_runtime.workspace_client (
    organization_id UUID NOT NULL,
    workspace_id UUID NOT NULL,
    client_id UUID NOT NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','suspended')),
    is_default BOOLEAN NOT NULL DEFAULT FALSE CHECK (NOT is_default OR status='active'),
    PRIMARY KEY (organization_id,workspace_id,client_id),
    FOREIGN KEY (organization_id,workspace_id) REFERENCES marie_runtime.workspace_identity(organization_id,id) ON DELETE CASCADE,
    FOREIGN KEY (organization_id,client_id) REFERENCES marie_runtime.tenant(organization_id,id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS workspace_client_one_default
    ON marie_runtime.workspace_client(organization_id,workspace_id) WHERE is_default;

-- A workspace gets its own ordinary root client, independent of optional sample data.
CREATE OR REPLACE FUNCTION marie_runtime.provision_workspace_client() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    client uuid := gen_random_uuid();
    client_slug text := 'default-' || client::text;
BEGIN
    IF TG_OP='UPDATE' AND EXISTS (
        SELECT FROM marie_runtime.workspace_client WHERE workspace_id=NEW.id AND is_default
    ) THEN RETURN NULL; END IF;
    INSERT INTO marie_runtime.tenant(id,organization_id,name,slug,path)
    VALUES (client,NEW.organization_id,'Default Client',client_slug,'/' || client_slug);
    INSERT INTO marie_runtime.workspace_client(organization_id,workspace_id,client_id,is_default)
    VALUES (NEW.organization_id,NEW.id,client,true);
    RETURN NULL;
END $$;
CREATE OR REPLACE TRIGGER provision_workspace_client AFTER INSERT ON marie_runtime.workspace_identity
    FOR EACH ROW EXECUTE FUNCTION marie_runtime.provision_workspace_client();

CREATE OR REPLACE TRIGGER restore_workspace_client AFTER UPDATE OF status ON marie_runtime.workspace_identity
    FOR EACH ROW WHEN (OLD.status='archived' AND NEW.status<>'archived')
    EXECUTE FUNCTION marie_runtime.provision_workspace_client();

CREATE OR REPLACE FUNCTION marie_runtime.check_default_client() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    PERFORM 1 FROM marie_runtime.tenant
        WHERE organization_id=NEW.organization_id AND id=NEW.client_id AND status='active' FOR SHARE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Default client must be active' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER check_default_client BEFORE INSERT OR UPDATE ON marie_runtime.workspace_client
    FOR EACH ROW WHEN (NEW.is_default) EXECUTE FUNCTION marie_runtime.check_default_client();

-- A swap may clear the old flag temporarily, but must install its replacement before commit.
CREATE OR REPLACE FUNCTION marie_runtime.require_default_client() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT FROM marie_runtime.workspace_identity
               WHERE organization_id=OLD.organization_id AND id=OLD.workspace_id AND status<>'archived')
       AND NOT EXISTS (SELECT FROM marie_runtime.workspace_client
                       WHERE organization_id=OLD.organization_id AND workspace_id=OLD.workspace_id AND is_default)
    THEN
        RAISE EXCEPTION 'Choose a replacement default client first' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END $$;
DROP TRIGGER IF EXISTS require_default_client ON marie_runtime.workspace_client;
CREATE CONSTRAINT TRIGGER require_default_client AFTER DELETE OR UPDATE ON marie_runtime.workspace_client
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW WHEN (OLD.is_default)
    EXECUTE FUNCTION marie_runtime.require_default_client();

CREATE OR REPLACE FUNCTION marie_runtime.guard_default_client_status() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT FROM marie_runtime.workspace_client
               WHERE organization_id=OLD.organization_id AND client_id=OLD.id AND is_default) THEN
        RAISE EXCEPTION 'Choose a replacement default client first' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER guard_default_client_status BEFORE UPDATE OF status ON marie_runtime.tenant
    FOR EACH ROW WHEN (NEW.status <> 'active') EXECUTE FUNCTION marie_runtime.guard_default_client_status();

CREATE TABLE IF NOT EXISTS marie_runtime.api_key (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(255),
    key_hash VARCHAR(255) NOT NULL UNIQUE,
    key_prefix VARCHAR(10) NOT NULL,
    key_type VARCHAR(10) NOT NULL CHECK (key_type IN ('mas', 'mau', 'deployment')),
    enabled BOOLEAN NOT NULL DEFAULT true,
    roles TEXT[] NOT NULL DEFAULT '{}',
    allowed_fabrics TEXT[] NOT NULL DEFAULT '{}',
    organization_id UUID REFERENCES marie_runtime.organization(id) ON DELETE CASCADE ON UPDATE CASCADE,
    workspace_id UUID,
    issued_by UUID,
    user_id UUID,
    service_principal_id UUID,
    rotated_from UUID UNIQUE,
    rotated_at TIMESTAMPTZ,
    CHECK (
        (key_type='deployment' AND organization_id IS NULL AND workspace_id IS NULL
         AND user_id IS NULL AND service_principal_id IS NULL AND issued_by IS NULL
         AND name IS NOT NULL AND btrim(name)<>'' AND cardinality(roles)>0
         AND roles <@ ARRAY['runtime-observability','runtime-routing-admin','event-management','job:cancel','gateway:service'])
        OR
        (organization_id IS NOT NULL AND workspace_id IS NOT NULL AND issued_by IS NOT NULL
         AND cardinality(allowed_fabrics)=0 AND (
           (key_type='mau' AND user_id IS NOT NULL AND user_id=issued_by AND service_principal_id IS NULL)
           OR (key_type='mas' AND user_id IS NULL AND service_principal_id IS NOT NULL)))
    ),
    FOREIGN KEY (organization_id,workspace_id) REFERENCES marie_runtime.workspace_identity(organization_id,id) ON DELETE CASCADE,
    FOREIGN KEY (organization_id,workspace_id,user_id)
        REFERENCES marie_runtime.workspace_membership(organization_id,workspace_id,user_id) ON DELETE CASCADE,
    FOREIGN KEY (organization_id,workspace_id,service_principal_id)
        REFERENCES marie_runtime.workspace_service_principal(organization_id,workspace_id,id) ON DELETE CASCADE,
    last_used_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS api_key_organization_id_idx ON marie_runtime.api_key(organization_id);
CREATE INDEX IF NOT EXISTS api_key_organization_id_user_id_idx ON marie_runtime.api_key(organization_id, user_id);
CREATE INDEX IF NOT EXISTS api_key_user_id_idx ON marie_runtime.api_key(user_id);
CREATE INDEX IF NOT EXISTS api_key_key_hash_idx ON marie_runtime.api_key(key_hash);
CREATE INDEX IF NOT EXISTS api_key_enabled_idx ON marie_runtime.api_key(enabled);

CREATE INDEX IF NOT EXISTS api_key_workspace ON marie_runtime.api_key(organization_id,workspace_id);

CREATE OR REPLACE FUNCTION marie_runtime.check_workspace_key() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='UPDATE' THEN
        IF (NEW.id,NEW.organization_id,NEW.workspace_id,NEW.issued_by,NEW.user_id,NEW.service_principal_id,
            NEW.key_type,NEW.key_hash,NEW.key_prefix,NEW.rotated_from,NEW.roles,NEW.allowed_fabrics)
           IS DISTINCT FROM
           (OLD.id,OLD.organization_id,OLD.workspace_id,OLD.issued_by,OLD.user_id,OLD.service_principal_id,
            OLD.key_type,OLD.key_hash,OLD.key_prefix,OLD.rotated_from,OLD.roles,OLD.allowed_fabrics) THEN
            RAISE EXCEPTION 'API key identity is immutable' USING ERRCODE='23514';
        END IF;
        IF (OLD.rotated_at IS NOT NULL AND OLD.rotated_at IS DISTINCT FROM NEW.rotated_at)
           OR (NEW.enabled AND NEW.rotated_at IS NOT NULL) THEN
            RAISE EXCEPTION 'Rotated key cannot be enabled' USING ERRCODE='23514';
        END IF;
        IF NOT NEW.enabled OR OLD.enabled THEN RETURN NEW; END IF;
    END IF;
    IF NEW.key_type='deployment' THEN
        IF NEW.rotated_from IS NOT NULL THEN RAISE EXCEPTION 'Use operator key provisioning'; END IF;
        RETURN NEW;
    END IF;
    PERFORM 1 FROM marie_runtime.workspace_membership w
    JOIN marie_runtime.workspace_identity i ON (i.organization_id,i.id)=(w.organization_id,w.workspace_id)
    JOIN marie_runtime.organization_membership m ON (m.organization_id,m.user_id)=(w.organization_id,w.user_id)
    JOIN marie_runtime."user" u ON u.id=w.user_id
    WHERE w.organization_id=NEW.organization_id AND w.workspace_id=NEW.workspace_id AND w.user_id=NEW.issued_by
      AND u.is_active AND w.status='active' AND i.status='active' AND m.status='active'
      AND (w.role='admin' OR (w.role='editor' AND NEW.key_type='mau'))
    FOR SHARE OF w,i,m,u;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Active workspace issuer required' USING ERRCODE='23514';
    END IF;
    IF NEW.key_type='mas' THEN
        PERFORM 1 FROM marie_runtime.workspace_service_principal
        WHERE id=NEW.service_principal_id AND workspace_id=NEW.workspace_id AND organization_id=NEW.organization_id
          AND status='active' AND NEW.roles <@ grants FOR SHARE;
        IF NOT FOUND THEN RAISE EXCEPTION 'Inactive service grant' USING ERRCODE='23514'; END IF;
    END IF;
    IF TG_OP='INSERT' AND NEW.rotated_from IS NOT NULL THEN
        UPDATE marie_runtime.api_key SET enabled=false, rotated_at=now(), updated_at=now()
        WHERE id=NEW.rotated_from AND enabled AND organization_id=NEW.organization_id AND workspace_id=NEW.workspace_id
          AND user_id IS NOT DISTINCT FROM NEW.user_id AND service_principal_id IS NOT DISTINCT FROM NEW.service_principal_id
          AND roles=NEW.roles;
        IF NOT FOUND THEN RAISE EXCEPTION 'Invalid rotation' USING ERRCODE='23514'; END IF;
    END IF;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER check_workspace_key BEFORE INSERT OR UPDATE ON marie_runtime.api_key
    FOR EACH ROW EXECUTE FUNCTION marie_runtime.check_workspace_key();

-- The active UI workspace is deliberately absent from this lookup.
CREATE OR REPLACE FUNCTION marie_runtime.resolve_workspace_key(digest TEXT)
RETURNS TABLE(key_id UUID, organization_id UUID, workspace_id UUID, user_id UUID, service_principal_id UUID, roles TEXT[])
LANGUAGE sql STABLE AS $$
    SELECT k.id,k.organization_id,k.workspace_id,k.user_id,k.service_principal_id,k.roles
    FROM marie_runtime.api_key k
    JOIN marie_runtime.workspace_identity i ON (i.organization_id,i.id)=(k.organization_id,k.workspace_id)
    LEFT JOIN marie_runtime.workspace_membership w
      ON (w.organization_id,w.workspace_id,w.user_id)=(k.organization_id,k.workspace_id,k.user_id)
    LEFT JOIN marie_runtime.organization_membership m ON (m.organization_id,m.user_id)=(k.organization_id,k.user_id)
    LEFT JOIN marie_runtime."user" u ON u.id=k.user_id
    LEFT JOIN marie_runtime.workspace_service_principal p
      ON (p.organization_id,p.workspace_id,p.id)=(k.organization_id,k.workspace_id,k.service_principal_id)
    WHERE k.key_hash=digest AND k.enabled AND i.status='active' AND (
      (k.key_type='mau' AND u.is_active AND m.status='active' AND w.status='active' AND w.role IN ('admin','editor'))
      OR (k.key_type='mas' AND p.status='active' AND k.roles <@ p.grants))
$$;
REVOKE ALL ON FUNCTION marie_runtime.resolve_workspace_key(TEXT) FROM PUBLIC;


-- A digest has exactly one owner. Only deployment keys carry infrastructure permissions.
CREATE OR REPLACE FUNCTION marie_runtime.resolve_gateway_key(digest TEXT)
RETURNS TABLE(key_id UUID, organization_id UUID, workspace_id UUID, user_id UUID,
              service_principal_id UUID, roles TEXT[], name TEXT, allowed_fabrics TEXT[])
LANGUAGE sql STABLE AS $$
    SELECT w.key_id,w.organization_id,w.workspace_id,w.user_id,w.service_principal_id,
           w.roles,NULL::text,'{}'::text[]
    FROM marie_runtime.resolve_workspace_key(digest) w
    UNION ALL
    SELECT k.id,NULL,NULL,NULL,NULL,k.roles,k.name::text,k.allowed_fabrics
    FROM marie_runtime.api_key k
    WHERE k.key_hash=digest AND k.key_type='deployment' AND k.enabled
$$;
REVOKE ALL ON FUNCTION marie_runtime.resolve_gateway_key(TEXT) FROM PUBLIC;
