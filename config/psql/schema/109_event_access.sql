CREATE TABLE IF NOT EXISTS marie_runtime.event_access_grant (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL REFERENCES marie_runtime.organization(id) ON DELETE CASCADE,
    user_id uuid NOT NULL,
    enabled boolean NOT NULL DEFAULT true,
    operator_disabled boolean NOT NULL DEFAULT false CHECK (NOT (enabled AND operator_disabled)),
    scopes text[] NOT NULL,
    sources text[] COLLATE "C" NOT NULL DEFAULT '{}',
    updated_at timestamptz NOT NULL DEFAULT now(),
    CHECK (cardinality(scopes)>0 AND array_position(scopes,NULL::text) IS NULL AND
           scopes <@ ARRAY['events:publish','events:emit','events:read','events:rules:write',
                           'events:deliveries:write','events:targets:write','events:sources:write'])
);
CREATE INDEX IF NOT EXISTS event_access_organization ON marie_runtime.event_access_grant(organization_id);

-- Organization events cannot use a Studio workspace key.
CREATE TABLE IF NOT EXISTS marie_runtime.event_credential (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid NOT NULL,
    user_id uuid NOT NULL,
    name text,
    key_hash text NOT NULL UNIQUE,
    enabled boolean NOT NULL DEFAULT true,
    FOREIGN KEY (organization_id,user_id)
        REFERENCES marie_runtime.organization_membership(organization_id,user_id) ON DELETE CASCADE
);
REVOKE ALL ON marie_runtime.event_credential FROM PUBLIC;

-- Several live keys can point to the same grant during rotation.
CREATE TABLE IF NOT EXISTS marie_runtime.event_credential_binding (
    api_key_id uuid PRIMARY KEY REFERENCES marie_runtime.event_credential(id) ON DELETE CASCADE,
    grant_id uuid NOT NULL REFERENCES marie_runtime.event_access_grant(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS event_credential_grant ON marie_runtime.event_credential_binding(grant_id);

CREATE OR REPLACE FUNCTION marie_runtime.event_access_for_key(p_key uuid, p_scope text)
RETURNS jsonb LANGUAGE sql STABLE AS $$
    SELECT jsonb_build_object(
        'principal_id',g.id,'credential_id',k.id,'user_id',u.id,'organization_id',g.organization_id,
        'scopes',g.scopes,'sources',g.sources
    )
    FROM marie_runtime.event_credential k
    JOIN marie_runtime.event_credential_binding b ON b.api_key_id=k.id
    JOIN marie_runtime.event_access_grant g ON g.id=b.grant_id AND g.user_id=k.user_id AND g.organization_id=k.organization_id
    JOIN marie_runtime."user" u ON u.id=k.user_id
    JOIN marie_runtime.organization_membership m ON m.user_id=u.id AND m.organization_id=g.organization_id
    WHERE k.id=p_key AND k.enabled AND u.is_active AND m.status='active'
        AND g.enabled AND (p_scope IS NULL OR p_scope=ANY(g.scopes))
$$;

CREATE OR REPLACE FUNCTION marie_runtime.event_access_for_token(p_hash text, p_scope text)
RETURNS jsonb LANGUAGE sql STABLE AS $$
    SELECT marie_runtime.event_access_for_key(k.id,p_scope)
    FROM marie_runtime.event_credential k WHERE k.key_hash=p_hash AND k.enabled
$$;

-- The trusted operator selects a principal for provisioning and rotation.
-- The organization API derives the principal from the API key's existing binding.
CREATE OR REPLACE FUNCTION marie_runtime.put_event_access_grant(
    p_org uuid, p_key uuid, p_principal uuid,
    p_scopes text[], p_sources text[]
) RETURNS uuid LANGUAGE plpgsql AS $$
DECLARE
    owner_user uuid;
    principal uuid;
    bound uuid;
    exact_source text;
    existing_grant marie_runtime.event_access_grant%ROWTYPE;
    org_prefix text := 'urn:marie:organization:' || p_org::text || ':';
BEGIN
    IF p_sources IS NULL OR EXISTS (SELECT FROM unnest(p_sources) uri
        WHERE uri IS NULL OR octet_length(uri) NOT BETWEEN 1 AND 2048) THEN
        RAISE EXCEPTION 'Expected exact event source URIs of at most 2048 bytes' USING ERRCODE='22023';
    END IF;
    p_sources := ARRAY(SELECT DISTINCT uri COLLATE "C" FROM unnest(p_sources) uri ORDER BY 1);
    SELECT k.user_id INTO owner_user
    FROM marie_runtime.event_credential k
    JOIN marie_runtime."user" u ON u.id=k.user_id AND u.is_active
    JOIN marie_runtime.organization_membership m ON m.user_id=k.user_id
        AND m.organization_id=k.organization_id AND m.status='active'
    WHERE k.organization_id=p_org
      AND k.id=p_key AND k.enabled;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'API key unavailable for this organization' USING ERRCODE='P0404';
    END IF;

    -- Concurrent first grants for a key must choose the same principal.
    PERFORM pg_advisory_xact_lock(hashtextextended('event-access:' || p_key::text, 0));
    SELECT grant_id INTO bound FROM marie_runtime.event_credential_binding WHERE api_key_id=p_key;
    IF bound IS NOT NULL AND p_principal IS NOT NULL AND bound<>p_principal THEN
        RAISE EXCEPTION 'Key is already bound to another event principal' USING ERRCODE='P0409';
    END IF;
    principal := coalesce(p_principal,bound,gen_random_uuid());
    SELECT * INTO existing_grant FROM marie_runtime.event_access_grant WHERE id=principal FOR UPDATE;
    IF FOUND AND (existing_grant.user_id<>owner_user OR existing_grant.organization_id<>p_org) THEN
        RAISE EXCEPTION 'Existing grant belongs to a different user or organization' USING ERRCODE='P0409';
    END IF;
    IF p_principal IS NULL AND existing_grant.operator_disabled THEN
        RAISE EXCEPTION 'This grant was disabled by a platform operator' USING ERRCODE='P0423';
    END IF;

    -- Restoring a revoked grant requires the same complete policy.
    -- An edit is a separate operation on the restored grant.
    IF p_principal IS NULL AND existing_grant.enabled IS FALSE AND (
        NOT (existing_grant.scopes <@ p_scopes AND existing_grant.scopes @> p_scopes)
        OR existing_grant.sources <> p_sources
    ) THEN
        RAISE EXCEPTION 'Restore the saved policy before editing this grant' USING ERRCODE='P0422';
    END IF;

    FOREACH exact_source IN ARRAY p_sources LOOP
        IF marie_runtime.scheduler_event_source(exact_source) OR lower(exact_source) LIKE 'urn:marie:webhook:%' THEN
            RAISE EXCEPTION 'Event source namespace is reserved' USING ERRCODE='42501';
        END IF;
        IF starts_with(lower(exact_source),'urn:marie:organization:') AND
           (NOT starts_with(exact_source,org_prefix) OR exact_source=org_prefix) THEN
            RAISE EXCEPTION 'Source is outside the organization namespace' USING ERRCODE='P0403';
        END IF;

        IF 'events:emit'=ANY(p_scopes) AND EXISTS (
            SELECT FROM marie_runtime.event_source_registration r
            WHERE r.organization_id=p_org AND r.source=exact_source AND r.kind='workflow'
              AND r.spec->>'publisher_principal_id'=principal::text
        ) THEN
            CONTINUE;
        END IF;
        IF p_principal IS NULL AND NOT (
            'events:publish'=ANY(p_scopes) AND (starts_with(exact_source,org_prefix) OR EXISTS (
                SELECT FROM {schema}.event_bus_source b
                WHERE b.organization_id=p_org AND b.source=exact_source AND b.producer_kind='external'
            ))
        ) THEN
            RAISE EXCEPTION 'Source namespace requires platform authorization' USING ERRCODE='P0403';
        END IF;
        IF 'events:publish'=ANY(p_scopes) THEN
            PERFORM marie_runtime.reserve_event_source(p_org,exact_source,'external');
        END IF;
    END LOOP;

    INSERT INTO marie_runtime.event_access_grant AS g(id,user_id,organization_id,scopes,sources)
        VALUES (principal,owner_user,p_org,p_scopes,p_sources)
        ON CONFLICT(id) DO UPDATE SET enabled=true,operator_disabled=false,
            scopes=excluded.scopes,sources=excluded.sources,updated_at=now()
        WHERE g.user_id=excluded.user_id AND g.organization_id=excluded.organization_id;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Existing grant belongs to a different user or organization' USING ERRCODE='P0409';
    END IF;

    INSERT INTO marie_runtime.event_credential_binding(api_key_id,grant_id) VALUES(p_key,principal)
        ON CONFLICT(api_key_id) DO NOTHING;
    IF NOT EXISTS (SELECT FROM marie_runtime.event_credential_binding
                   WHERE api_key_id=p_key AND grant_id=principal) THEN
        RAISE EXCEPTION 'Key is already bound to another event principal' USING ERRCODE='P0409';
    END IF;
    IF marie_runtime.event_access_for_key(p_key,NULL) IS NULL THEN
        RAISE EXCEPTION 'API key or user is inactive or outside the organization grant'
            USING ERRCODE='P0409';
    END IF;
    RETURN principal;
END $$;
