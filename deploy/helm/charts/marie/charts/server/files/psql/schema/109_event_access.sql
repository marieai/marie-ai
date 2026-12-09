-- Studio remains the issuer and revocation authority for both mas_ and mau_ keys.
-- Only the event-specific delegation lives in the shared runtime registry.
CREATE TABLE IF NOT EXISTS marie_runtime.event_access_grant (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id uuid NOT NULL REFERENCES marie_runtime.tenant(id) ON DELETE CASCADE,
    user_id uuid NOT NULL,
    workspace_id uuid,
    enabled boolean NOT NULL DEFAULT true,
    scopes text[] NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now(),
    CHECK (cardinality(scopes)>0 AND array_position(scopes,NULL::text) IS NULL AND
           scopes <@ ARRAY['events:publish','events:emit','events:read','events:rules:write',
                           'events:deliveries:write','events:targets:write','events:sources:write']),
    CHECK (workspace_id IS NULL OR
           (workspace_id<>'00000000-0000-0000-0000-000000000000' AND scopes <@ ARRAY['events:publish','events:emit']))
);
-- A disabled row from installations without revocation provenance is locked
-- until an operator restores it. Subsequent retries retain tenant revocations.
DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM information_schema.columns WHERE table_schema='marie_runtime'
                   AND table_name='event_access_grant' AND column_name='operator_disabled') THEN
        ALTER TABLE marie_runtime.event_access_grant ADD COLUMN operator_disabled boolean NOT NULL DEFAULT false;
        UPDATE marie_runtime.event_access_grant SET operator_disabled=true WHERE NOT enabled;
        ALTER TABLE marie_runtime.event_access_grant ADD CHECK (NOT (enabled AND operator_disabled));
    END IF;
END $$;
CREATE INDEX IF NOT EXISTS event_access_tenant ON marie_runtime.event_access_grant(tenant_id);

-- Identity is a Studio key UUID, never the bearer or a copy of its secret.
-- Several live keys can point to the same grant during rotation.
CREATE TABLE IF NOT EXISTS marie_runtime.event_credential_binding (
    api_key_id uuid PRIMARY KEY,
    grant_id uuid NOT NULL REFERENCES marie_runtime.event_access_grant(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS event_credential_grant ON marie_runtime.event_credential_binding(grant_id);

CREATE TABLE IF NOT EXISTS marie_runtime.event_access_source (
    grant_id uuid NOT NULL REFERENCES marie_runtime.event_access_grant(id) ON DELETE CASCADE,
    source text COLLATE "C" NOT NULL,
    source_digest bytea NOT NULL CHECK (source_digest=sha256(convert_to(source,'UTF8'))),
    subtree boolean NOT NULL,
    origin_digest bytea,
    PRIMARY KEY(grant_id,source_digest,subtree)
);
-- Registrations created before the tenant editor were provisioned by operators.
ALTER TABLE marie_runtime.event_access_source
    ADD COLUMN IF NOT EXISTS operator_authorized boolean NOT NULL DEFAULT true;
CREATE INDEX IF NOT EXISTS event_access_source_origin ON marie_runtime.event_access_source(origin_digest)
    WHERE origin_digest IS NOT NULL;
CREATE INDEX IF NOT EXISTS event_access_source_digest ON marie_runtime.event_access_source(source_digest);

-- The shared scheduler can boot before Studio is installed. Fail closed until
-- the current credential, user, membership and (if scoped) workspace are readable.
CREATE OR REPLACE FUNCTION marie_runtime.event_access_for_key(p_key uuid, p_scope text)
RETURNS jsonb LANGUAGE plpgsql STABLE AS $$
DECLARE
    authority jsonb;
    ws uuid;
BEGIN
    IF p_key IS NULL OR to_regclass('marie_studio.api_key') IS NULL
       OR to_regclass('marie_studio."user"') IS NULL OR to_regclass('marie_studio.organization_membership') IS NULL THEN
        RETURN NULL;
    END IF;
    SELECT jsonb_build_object(
        'principal_id',g.id,'credential_id',k.id,'user_id',u.id,'organization_id',t.organization_id,
        'tenant_id',t.id,'workspace_id',g.workspace_id,'scopes',g.scopes,
        'sources',coalesce((SELECT jsonb_agg(s.source) FROM marie_runtime.event_access_source s
                                  WHERE s.grant_id=g.id AND NOT s.subtree),'[]'::jsonb),
        'source_subtrees',coalesce((SELECT jsonb_agg(s.source) FROM marie_runtime.event_access_source s
                                  WHERE s.grant_id=g.id AND s.subtree),'[]'::jsonb)
    ),g.workspace_id INTO authority,ws
    FROM marie_studio.api_key k
    JOIN marie_runtime.event_credential_binding b ON b.api_key_id=k.id
    JOIN marie_runtime.event_access_grant g ON g.id=b.grant_id AND g.user_id=k.user_id
    JOIN marie_runtime.tenant t ON t.id=g.tenant_id AND t.organization_id=k.organization_id
    JOIN marie_studio."user" u ON u.id=k.user_id
    JOIN marie_studio.organization_membership m ON m.user_id=u.id AND m.organization_id=t.organization_id
    WHERE k.id=p_key AND k.enabled AND k.key_type IN ('mas','mau') AND u.is_active AND m.status='active'
        AND t.status='active' AND g.enabled AND (p_scope IS NULL OR p_scope=ANY(g.scopes));
    IF ws IS NOT NULL THEN
        IF to_regclass('marie_studio.workspace') IS NULL THEN RETURN NULL; END IF;
        PERFORM 1 FROM marie_studio.workspace w WHERE w.id=ws
            AND w.organization_id=(authority->>'organization_id')::uuid AND w.owner_id=(authority->>'user_id')::uuid
            AND w.owner_type='user' AND w.status='active';
        IF NOT FOUND THEN RETURN NULL; END IF;
    END IF;
    RETURN authority;
END $$;

CREATE OR REPLACE FUNCTION marie_runtime.event_access_for_token(p_hash text, p_scope text)
RETURNS jsonb LANGUAGE plpgsql STABLE AS $$
DECLARE
    key_id uuid;
BEGIN
    IF to_regclass('marie_studio.api_key') IS NULL THEN RETURN NULL; END IF;
    SELECT k.id INTO key_id FROM marie_studio.api_key k WHERE k.key_hash=p_hash AND k.enabled;
    RETURN marie_runtime.event_access_for_key(key_id,p_scope);
END $$;

CREATE OR REPLACE FUNCTION marie_runtime.scheduler_event_source(uri text)
RETURNS boolean LANGUAGE sql IMMUTABLE STRICT AS $$
    SELECT lower(uri) LIKE ANY(ARRAY['urn:marie:review:%','urn:marie:suspension:%','urn:marie:timer:%'])
        OR lower(uri) ~ '^urn:marie:job(:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}){1,2}$'
$$;

-- Used by the trusted CLI and the tenant administration API. A tenant admin
-- supplies an organization and a key; the existing binding determines the
-- principal. Only the trusted operator can choose a principal or workspace.
CREATE OR REPLACE FUNCTION marie_runtime.put_event_access_grant(
    p_org uuid, p_tenant uuid, p_key uuid, p_principal uuid, p_workspace uuid,
    p_scopes text[], p_sources jsonb
) RETURNS uuid LANGUAGE plpgsql AS $$
DECLARE
    owner_org uuid;
    owner_user uuid;
    principal uuid;
    bound uuid;
    exact_source text;
    existing_grant marie_runtime.event_access_grant%ROWTYPE;
    native_sources text[] := '{}';
BEGIN
    IF EXISTS (SELECT FROM jsonb_to_recordset(p_sources) n(source text)
               WHERE marie_runtime.scheduler_event_source(n.source) OR lower(n.source) LIKE 'urn:marie:webhook:%') THEN
        RAISE EXCEPTION 'Event source namespace is reserved' USING ERRCODE='42501';
    END IF;
    SELECT t.organization_id,k.user_id INTO owner_org,owner_user
    FROM marie_runtime.tenant t JOIN marie_studio.api_key k ON k.organization_id=t.organization_id
    JOIN marie_studio."user" u ON u.id=k.user_id AND u.is_active
    JOIN marie_studio.organization_membership m ON m.user_id=k.user_id
        AND m.organization_id=k.organization_id AND m.status='active'
    WHERE t.id=p_tenant AND t.status='active' AND (p_org IS NULL OR t.organization_id=p_org)
      AND k.id=p_key AND k.enabled AND k.key_type IN ('mau','mas');
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Studio key unavailable for this tenant' USING ERRCODE='P0404';
    END IF;

    -- Administration is infrequent. Serialize grants to prevent phantom
    -- overlapping subtree registrations and races creating a principal by key.
    PERFORM pg_advisory_xact_lock(hashtextextended('event-access-source-policy',0));
    SELECT grant_id INTO bound FROM marie_runtime.event_credential_binding WHERE api_key_id=p_key;
    IF bound IS NOT NULL AND p_principal IS NOT NULL AND bound<>p_principal THEN
        RAISE EXCEPTION 'Key is already bound to another event principal' USING ERRCODE='P0409';
    END IF;
    principal := coalesce(p_principal,bound,gen_random_uuid());
    SELECT * INTO existing_grant FROM marie_runtime.event_access_grant WHERE id=principal FOR UPDATE;
    IF FOUND AND (existing_grant.user_id<>owner_user OR existing_grant.tenant_id<>p_tenant
        OR existing_grant.workspace_id IS DISTINCT FROM p_workspace) THEN
        RAISE EXCEPTION 'Existing grant belongs to a different user, tenant or workspace' USING ERRCODE='P0409';
    END IF;
    IF p_org IS NOT NULL AND existing_grant.operator_disabled THEN
        RAISE EXCEPTION 'This grant was disabled by a platform operator' USING ERRCODE='P0423';
    END IF;

    -- Restoring a tenant-revoked grant requires the same complete policy.
    -- An edit is a separate operation on the restored grant.
    IF p_org IS NOT NULL AND existing_grant.enabled IS FALSE AND (
        NOT (existing_grant.scopes <@ p_scopes AND existing_grant.scopes @> p_scopes) OR EXISTS (
            SELECT FROM (
                SELECT source,subtree FROM marie_runtime.event_access_source WHERE grant_id=principal
                UNION ALL SELECT n.source,n.subtree FROM jsonb_to_recordset(p_sources) n(source text,subtree boolean)
            ) policies GROUP BY source,subtree HAVING count(*)=1
        )
    ) THEN
        RAISE EXCEPTION 'Restore the saved policy before editing this grant' USING ERRCODE='P0422';
    END IF;

    IF 'events:emit'=ANY(p_scopes) THEN
        native_sources := ARRAY(SELECT DISTINCT r.source FROM marie_runtime.event_source_registration r
            JOIN jsonb_to_recordset(p_sources) n(source text,subtree boolean) ON n.source=r.source AND NOT n.subtree
            WHERE r.organization_id=owner_org AND r.kind='workflow' AND r.enabled
              AND (r.legacy_use_scope IS NULL OR (r.legacy_use_scope->>'tenant_id')::uuid=p_tenant)
              AND (r.legacy_use_scope IS NULL OR (r.legacy_use_scope->>'workspace_id')::uuid IS NOT DISTINCT FROM p_workspace)
              AND r.spec->>'publisher_principal_id'=principal::text);
    END IF;

    IF EXISTS (SELECT FROM jsonb_to_recordset(p_sources) n(source text)
        WHERE starts_with(lower(n.source),'urn:marie:tenant:') AND (
            NOT starts_with(n.source,'urn:marie:tenant:'||p_tenant::text||':')
            OR length(n.source)<=length('urn:marie:tenant:'||p_tenant::text||':')
        )
    ) THEN
        RAISE EXCEPTION 'Source is outside the tenant namespace' USING ERRCODE='P0403';
    END IF;
    IF p_org IS NOT NULL AND EXISTS (
        SELECT FROM jsonb_to_recordset(p_sources) n(source text, subtree boolean, origin text)
        WHERE NOT (
            ('events:publish'=ANY(p_scopes) AND (
                (NOT n.subtree AND (starts_with(n.source,'urn:marie:tenant:'||p_tenant::text||':') OR EXISTS (
                    SELECT FROM {schema}.event_bus_source b
                    WHERE b.source_digest=sha256(convert_to(n.source,'UTF8')) AND b.source=n.source
                      AND b.organization_id=p_org AND b.producer_kind='external' AND (b.tenant_id=p_tenant OR EXISTS (
                          SELECT FROM marie_runtime.event_source_registration r WHERE r.organization_id=p_org
                            AND r.source=b.source AND r.kind='external' AND r.enabled AND r.legacy_use_scope IS NULL
                      ))
                ))) OR EXISTS (
                    SELECT FROM marie_runtime.event_access_source s JOIN marie_runtime.event_access_grant g ON g.id=s.grant_id
                    WHERE s.operator_authorized AND s.subtree AND s.origin_digest=decode(n.origin,'hex')
                      AND g.tenant_id=p_tenant AND (g.enabled OR (g.id=principal AND NOT g.operator_disabled))
                      AND 'events:publish'=ANY(g.scopes)
                      AND starts_with(rtrim(regexp_replace(n.source,'^[^:]+://[^/]*',''),'/')||'/',
                                      rtrim(regexp_replace(s.source,'^[^:]+://[^/]*',''),'/')||'/')
                )
            )) OR (NOT n.subtree AND n.source=ANY(native_sources))
        )
    ) THEN
        RAISE EXCEPTION 'Source namespace requires platform authorization' USING ERRCODE='P0403';
    END IF;

    INSERT INTO marie_runtime.event_access_grant AS g(id,user_id,tenant_id,workspace_id,scopes)
        VALUES (principal,owner_user,p_tenant,p_workspace,p_scopes)
        ON CONFLICT(id) DO UPDATE SET enabled=true,operator_disabled=false,scopes=excluded.scopes,updated_at=now()
        WHERE g.user_id=excluded.user_id AND g.tenant_id=excluded.tenant_id
          AND g.workspace_id IS NOT DISTINCT FROM excluded.workspace_id;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Existing grant belongs to a different user, tenant or workspace' USING ERRCODE='P0409';
    END IF;

    -- Python computes the origin hash with the same URI parser as authorization.
    -- Within a common origin, compare the case-sensitive path on segment boundaries.
    IF EXISTS (
        SELECT FROM jsonb_to_recordset(p_sources) n(source text, subtree boolean, origin text)
        JOIN marie_runtime.event_access_source s ON
            s.source_digest=sha256(convert_to(n.source,'UTF8')) OR s.origin_digest=decode(n.origin,'hex')
        JOIN marie_runtime.event_access_grant g ON g.id=s.grant_id
        CROSS JOIN LATERAL (SELECT
            rtrim(regexp_replace(n.source,'^[^:]+://[^/]*',''),'/')||'/' AS new_path,
            rtrim(regexp_replace(s.source,'^[^:]+://[^/]*',''),'/')||'/' AS old_path
        ) paths
        WHERE g.tenant_id<>p_tenant AND g.enabled AND NOT (
            NOT n.subtree AND NOT s.subtree AND s.source=n.source AND EXISTS (
                SELECT FROM marie_runtime.event_source_registration r JOIN marie_runtime.tenant sibling
                  ON sibling.organization_id=r.organization_id AND sibling.id=g.tenant_id
                WHERE r.organization_id=owner_org AND r.source=n.source AND r.enabled AND r.legacy_use_scope IS NULL
                  AND r.kind='external'
            )
        ) AND (
            s.source=n.source OR (s.origin_digest=decode(n.origin,'hex') AND (
                (n.subtree AND starts_with(paths.old_path,paths.new_path)) OR
                (s.subtree AND starts_with(paths.new_path,paths.old_path))
            ))
        )
    ) THEN
        RAISE EXCEPTION 'Event source policy overlaps another tenant' USING ERRCODE='P0409';
    END IF;

    DELETE FROM marie_runtime.event_access_source s WHERE s.grant_id=principal AND NOT EXISTS (
        SELECT FROM jsonb_to_recordset(p_sources) n(source text,subtree boolean)
        WHERE n.source=s.source AND n.subtree=s.subtree);
    INSERT INTO marie_runtime.event_access_source AS s(grant_id,source,source_digest,subtree,origin_digest,operator_authorized)
        SELECT principal,n.source,sha256(convert_to(n.source,'UTF8')),n.subtree,decode(n.origin,'hex'),p_org IS NULL
        FROM jsonb_to_recordset(p_sources) n(source text, subtree boolean, origin text)
        ON CONFLICT(grant_id,source_digest,subtree) DO UPDATE SET operator_authorized=s.operator_authorized OR excluded.operator_authorized;
    IF 'events:publish'=ANY(p_scopes) THEN
        FOR exact_source IN SELECT s.source FROM marie_runtime.event_access_source s
            WHERE s.grant_id=principal AND NOT s.subtree AND NOT (s.source=ANY(native_sources)) ORDER BY s.source_digest
        LOOP
            PERFORM marie_runtime.reserve_event_source(owner_org,p_tenant,exact_source,'external');
        END LOOP;
    END IF;

    INSERT INTO marie_runtime.event_credential_binding(api_key_id,grant_id) VALUES(p_key,principal)
        ON CONFLICT(api_key_id) DO NOTHING;
    IF NOT EXISTS (SELECT FROM marie_runtime.event_credential_binding
                   WHERE api_key_id=p_key AND grant_id=principal) THEN
        RAISE EXCEPTION 'Key is already bound to another event principal' USING ERRCODE='P0409';
    END IF;
    IF marie_runtime.event_access_for_key(p_key,NULL) IS NULL THEN
        RAISE EXCEPTION 'Studio key, user, membership, workspace or tenant is inactive or outside the grant'
            USING ERRCODE='P0409';
    END IF;
    RETURN principal;
END $$;
