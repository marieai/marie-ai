ALTER TABLE {schema}.dag
    ADD COLUMN IF NOT EXISTS run_owner text,
    ADD COLUMN IF NOT EXISTS owner_epoch bigint NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS run_lease_expires_at timestamptz;
ALTER TABLE {schema}.job ADD COLUMN IF NOT EXISTS dag_owner_epoch bigint;
ALTER TABLE {schema}.job_attempt ADD COLUMN IF NOT EXISTS dag_owner_epoch bigint;

CREATE INDEX IF NOT EXISTS dag_active_owner_idx ON {schema}.dag (run_owner, id)
    WHERE state IN ('created','active','suspended') AND run_owner IS NOT NULL;

-- Keep history on completion and affinity on resume. An explicit reset releases the claim.
CREATE OR REPLACE FUNCTION {schema}.clear_dag_run_owner() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    NEW.run_owner := NULL;
    NEW.run_lease_expires_at := NULL;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS dag_clear_run_owner ON {schema}.dag;
CREATE TRIGGER dag_clear_run_owner BEFORE UPDATE OF state ON {schema}.dag
FOR EACH ROW WHEN (NEW.state='created' AND OLD.state IS DISTINCT FROM NEW.state
    AND current_setting('marie.suspension_resume', true) IS DISTINCT FROM 'on')
EXECUTE FUNCTION {schema}.clear_dag_run_owner();

CREATE OR REPLACE FUNCTION {schema}.claim_dag(
    p_id uuid, p_queues text[], p_owner text, p_ttl interval, p_publish boolean
) RETURNS bigint LANGUAGE plpgsql AS $$
DECLARE
    d RECORD;
    epoch bigint;
BEGIN
    IF p_owner IS NULL OR p_ttl IS NULL OR p_ttl <= interval '0' THEN
        RETURN NULL;
    END IF;
    SELECT id, state, started_on, run_owner, owner_epoch, run_lease_expires_at,
           event_organization_id INTO d
    FROM {schema}.dag AS dag
    WHERE dag.id = p_id AND state IN ('created','active')
      AND (p_queues IS NULL OR (submission_name = ANY(p_queues)
        AND EXISTS (SELECT FROM {schema}.job j WHERE j.dag_id=p_id)
        AND NOT EXISTS (SELECT FROM {schema}.job j WHERE j.dag_id=p_id
                        AND j.name IS DISTINCT FROM dag.submission_name)))
    FOR NO KEY UPDATE SKIP LOCKED;
    IF NOT FOUND THEN RETURN NULL; END IF;
    IF d.run_owner IS NOT NULL AND d.run_lease_expires_at > clock_timestamp() THEN
        IF d.run_owner <> p_owner THEN RETURN NULL; END IF;
        IF d.state = 'created' THEN
            UPDATE {schema}.dag SET state='active' WHERE id=p_id;
        END IF;
        RETURN d.owner_epoch;
    END IF;
    -- Do not adopt a DAG with a still-running old or pre-migration attempt.
    -- Normal terminal handling or expired-job recovery makes it claimable.
    IF EXISTS (SELECT FROM {schema}.job WHERE dag_id=p_id AND state='active') THEN
        RETURN NULL;
    END IF;
    UPDATE {schema}.dag SET state='active', started_on=COALESCE(started_on,now()),
        run_owner=p_owner, owner_epoch=owner_epoch+1,
        run_lease_expires_at=clock_timestamp()+p_ttl
    WHERE id=p_id RETURNING owner_epoch INTO epoch;
    IF p_publish AND d.event_organization_id IS NOT NULL AND d.started_on IS NULL THEN
        PERFORM {schema}.event_bus_publish_dag_phase(p_id, 'started');
    END IF;
    RETURN epoch;
END $$;

CREATE OR REPLACE FUNCTION {schema}.resolve_owned_dag(
    p_id uuid, p_owner text, p_epoch bigint, p_publish boolean
) RETURNS text LANGUAGE plpgsql AS $$
DECLARE
    current_state text;
BEGIN
    PERFORM 1 FROM {schema}.dag WHERE id=p_id AND run_owner=p_owner AND owner_epoch=p_epoch
        AND state='active' AND run_lease_expires_at > clock_timestamp() FOR NO KEY UPDATE;
    IF NOT FOUND THEN
        RETURN (SELECT state FROM {schema}.dag WHERE id=p_id);
    END IF;
    current_state := {schema}.resolve_dag_state(p_id);
    IF p_publish AND current_state IN ('completed','failed') THEN
        PERFORM {schema}.event_bus_publish_dag_phase(p_id, current_state);
    END IF;
    RETURN current_state;
END $$;
