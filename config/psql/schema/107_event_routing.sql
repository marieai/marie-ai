-- The hash selects a reader. Scope and target ordering compare the full lane.
CREATE OR REPLACE FUNCTION {schema}.event_match_shard(e {schema}.event_log)
RETURNS smallint LANGUAGE sql IMMUTABLE AS $$
    SELECT (get_byte(sha256(convert_to(jsonb_build_array(e.bus,e.organization_id,
        e.source, e.payload->>'subject', CASE WHEN e.payload->>'subject' IS NULL THEN e.event_id END)::text,'UTF8')),0) & 63)::smallint
$$;
CREATE OR REPLACE FUNCTION {schema}.set_event_match_shard() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    SELECT {schema}.event_match_shard(e) INTO STRICT NEW.match_shard
    FROM {schema}.event_log e WHERE e.event_log_id=NEW.event_log_id AND e.bus='default';
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS event_match_shard ON {schema}.event_bus_pending;
CREATE TRIGGER event_match_shard BEFORE INSERT ON {schema}.event_bus_pending
    FOR EACH ROW EXECUTE FUNCTION {schema}.set_event_match_shard();
CREATE INDEX IF NOT EXISTS event_match_shard_head ON {schema}.event_bus_pending(match_shard,event_log_id);

-- Rule revisions are immutable. The publish gate establishes the first eligible
-- broker position even when a new rule is enabled while the matcher is behind.
CREATE TABLE IF NOT EXISTS {schema}.event_rule (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id uuid CHECK (organization_id <> '00000000-0000-0000-0000-000000000000'),
    name text NOT NULL,
    deleted boolean NOT NULL DEFAULT false,
    revision integer NOT NULL DEFAULT 1,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS event_rule_scope ON {schema}.event_rule(organization_id);

CREATE TABLE IF NOT EXISTS {schema}.event_rule_revision (
    rule_id uuid NOT NULL REFERENCES {schema}.event_rule(id) ON DELETE CASCADE,
    revision integer NOT NULL,
    after_position bigint NOT NULL,
    enabled boolean NOT NULL,
    pattern jsonb NOT NULL,
    targets jsonb NOT NULL,
    PRIMARY KEY(rule_id, revision)
);
CREATE INDEX IF NOT EXISTS event_rule_effective ON {schema}.event_rule_revision(rule_id, after_position DESC, revision DESC);

CREATE TABLE IF NOT EXISTS {schema}.event_replay (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    rule_id uuid NOT NULL REFERENCES {schema}.event_rule(id),
    request_id text NOT NULL,
    parameters jsonb NOT NULL,
    revision integer NOT NULL,
    matched bigint NOT NULL DEFAULT 0,
    created_deliveries bigint NOT NULL DEFAULT 0,
    status text NOT NULL DEFAULT 'completed',
    through_position bigint NOT NULL DEFAULT 0,
    cursor_position bigint NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(rule_id, request_id)
);

CREATE INDEX IF NOT EXISTS event_replay_pending ON {schema}.event_replay(created_at) WHERE status='running';

CREATE TABLE IF NOT EXISTS {schema}.event_delivery (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    rule_id uuid NOT NULL REFERENCES {schema}.event_rule(id),
    revision integer NOT NULL,
    target_id text NOT NULL,
    organization_id uuid CHECK (organization_id <> '00000000-0000-0000-0000-000000000000'),
    event_id uuid NOT NULL,
    event_log_id bigint NOT NULL REFERENCES {schema}.event_bus_receipt(event_log_id),
    run_scope text NOT NULL,
    order_key text,
    block_on_dead boolean NOT NULL,
    input jsonb NOT NULL,
    status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','in_flight','retrying','succeeded','dead','skipped')),
    attempts integer NOT NULL DEFAULT 0,
    total_attempts integer NOT NULL DEFAULT 0,
    max_attempts integer NOT NULL DEFAULT 10,
    max_age_seconds integer NOT NULL DEFAULT 86400,
    exhausted_limit text,
    target_code text,
    retry_started_at timestamptz,
    retry_deadline timestamptz,
    next_attempt_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    lease_token uuid,
    lease_until timestamptz,
    last_error text,
    receipt jsonb,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    completed_at timestamptz,
    UNIQUE(rule_id, target_id, event_id, run_scope),
    FOREIGN KEY(rule_id, revision) REFERENCES {schema}.event_rule_revision(rule_id, revision)
);
CREATE OR REPLACE FUNCTION {schema}.validate_event_delivery_reference() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (
        SELECT FROM {schema}.event_bus_receipt e
        JOIN {schema}.event_rule r ON r.id=NEW.rule_id
        JOIN {schema}.event_rule_revision v ON v.rule_id=r.id AND v.revision=NEW.revision
        WHERE e.event_log_id=NEW.event_log_id AND e.event_id=NEW.event_id
          AND e.organization_id IS NOT DISTINCT FROM NEW.organization_id
          AND r.organization_id IS NOT DISTINCT FROM NEW.organization_id
          AND EXISTS (SELECT FROM jsonb_array_elements(v.targets) t WHERE t->>'id'=NEW.target_id)
    ) THEN
        RAISE EXCEPTION 'Delivery must reference its canonical event and pinned target'
            USING ERRCODE='23503';
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS event_delivery_reference ON {schema}.event_delivery;
CREATE TRIGGER event_delivery_reference
    BEFORE INSERT OR UPDATE OF event_log_id,event_id,organization_id,rule_id,revision,target_id
    ON {schema}.event_delivery FOR EACH ROW EXECUTE FUNCTION {schema}.validate_event_delivery_reference();

CREATE OR REPLACE VIEW {schema}.event_delivery_readable AS
    SELECT d.*, e.payload AS event, t.target
    FROM {schema}.event_delivery d
    JOIN {schema}.event_bus_readable e ON e.event_log_id=d.event_log_id
    JOIN {schema}.event_rule_revision v ON (v.rule_id,v.revision)=(d.rule_id,d.revision)
    CROSS JOIN LATERAL jsonb_array_elements(v.targets) t(target)
    WHERE t.target->>'id'=d.target_id;
CREATE INDEX IF NOT EXISTS event_delivery_due ON {schema}.event_delivery(next_attempt_at, event_log_id)
    WHERE status IN ('pending','retrying');
CREATE INDEX IF NOT EXISTS event_delivery_leases ON {schema}.event_delivery(lease_until) WHERE status='in_flight';
CREATE INDEX IF NOT EXISTS event_delivery_lane ON {schema}.event_delivery(rule_id,target_id,run_scope,order_key,event_log_id)
    WHERE status IN ('pending','retrying','in_flight','dead');
CREATE INDEX IF NOT EXISTS event_delivery_scoped ON {schema}.event_delivery(organization_id,created_at DESC);
CREATE INDEX IF NOT EXISTS event_delivery_event ON {schema}.event_delivery(event_id);
CREATE TABLE IF NOT EXISTS {schema}.event_delivery_attempt (
    delivery_id uuid NOT NULL REFERENCES {schema}.event_delivery(id),
    number integer NOT NULL,
    started_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    finished_at timestamptz,
    outcome text,
    error text,
    target_code text,
    PRIMARY KEY(delivery_id,number)
);

CREATE OR REPLACE FUNCTION {schema}.set_event_retry_deadline() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.retry_deadline := NEW.retry_started_at + make_interval(secs=>NEW.max_age_seconds);
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS event_retry_deadline ON {schema}.event_delivery;
CREATE TRIGGER event_retry_deadline BEFORE INSERT OR UPDATE OF retry_started_at,max_age_seconds ON {schema}.event_delivery
    FOR EACH ROW EXECUTE FUNCTION {schema}.set_event_retry_deadline();
CREATE INDEX IF NOT EXISTS event_delivery_deadline ON {schema}.event_delivery(retry_deadline)
    WHERE status IN ('pending','retrying');
CREATE INDEX IF NOT EXISTS event_delivery_inflight_org ON {schema}.event_delivery(organization_id) WHERE status='in_flight';
CREATE TABLE IF NOT EXISTS {schema}.event_delivery_disposition (
    delivery_id uuid NOT NULL REFERENCES {schema}.event_delivery(id),
    request_id text NOT NULL,
    actor text NOT NULL,
    action text NOT NULL CHECK(action IN ('pending','skipped')),
    previous_attempts integer NOT NULL,
    previous_error text,
    previous_exhausted_limit text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY(delivery_id,request_id)
);
CREATE OR REPLACE FUNCTION {schema}.event_bus_delivery_complete(uuid)
RETURNS boolean LANGUAGE sql STABLE AS $$
    SELECT NOT EXISTS (
        SELECT FROM {schema}.event_delivery
        WHERE event_id=$1 AND status NOT IN ('succeeded','skipped')
    ) AND NOT EXISTS (
        SELECT FROM {schema}.event_bus_receipt e JOIN {schema}.event_rule r
            ON r.organization_id IS NOT DISTINCT FROM e.organization_id
        JOIN {schema}.event_replay p ON p.rule_id=r.id AND p.status='running'
        WHERE e.event_id=$1 AND e.event_log_id>p.cursor_position AND e.event_log_id<=p.through_position
    )
$$;
