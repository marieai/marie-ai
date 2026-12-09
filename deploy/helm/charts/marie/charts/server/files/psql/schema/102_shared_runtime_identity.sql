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

CREATE TABLE IF NOT EXISTS marie_runtime.api_key (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(255),
    key_hash VARCHAR(255) NOT NULL UNIQUE,
    key_prefix VARCHAR(10) NOT NULL,
    key_type VARCHAR(10) NOT NULL CHECK (key_type IN ('mas', 'mau')),
    enabled BOOLEAN NOT NULL DEFAULT true,
    roles TEXT[] NOT NULL DEFAULT '{}',
    organization_id UUID NOT NULL REFERENCES marie_runtime.organization(id) ON DELETE CASCADE ON UPDATE CASCADE,
    user_id UUID NOT NULL REFERENCES marie_runtime."user"(id) ON DELETE CASCADE ON UPDATE CASCADE,
    last_used_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS api_key_organization_id_idx ON marie_runtime.api_key(organization_id);
CREATE INDEX IF NOT EXISTS api_key_organization_id_user_id_idx ON marie_runtime.api_key(organization_id, user_id);
CREATE INDEX IF NOT EXISTS api_key_user_id_idx ON marie_runtime.api_key(user_id);
CREATE INDEX IF NOT EXISTS api_key_key_hash_idx ON marie_runtime.api_key(key_hash);
CREATE INDEX IF NOT EXISTS api_key_enabled_idx ON marie_runtime.api_key(enabled);
