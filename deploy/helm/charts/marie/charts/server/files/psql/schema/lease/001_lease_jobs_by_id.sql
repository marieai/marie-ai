CREATE OR REPLACE FUNCTION {schema}.lease_jobs_by_id(
  _ids   uuid[],
  _ttl   interval,
  _owner text,
  _name  text,
  _require_owner boolean
)
RETURNS uuid[]
LANGUAGE sql
SET jit = off
AS
$$
  WITH requested(id, ord) AS (
    SELECT *
    FROM unnest(_ids) WITH ORDINALITY
  ),
  owners AS MATERIALIZED (
    SELECT d.id, d.owner_epoch, d.run_lease_expires_at
    FROM {schema}.dag d
    WHERE d.id IN (SELECT j.dag_id FROM {schema}.job j JOIN requested r ON r.id=j.id)
      AND ((NOT _require_owner AND d.run_owner IS NULL)
        OR (d.run_owner=_owner AND d.state='active' AND d.run_lease_expires_at > clock_timestamp()))
    ORDER BY d.id FOR SHARE OF d
  ),
  cand AS (
    SELECT j.id, r.ord, d.owner_epoch, d.run_lease_expires_at
    FROM {schema}.job j
    JOIN requested r ON r.id = j.id
    LEFT JOIN owners d ON d.id=j.dag_id
    WHERE (d.id IS NOT NULL OR (j.dag_id IS NULL AND NOT _require_owner))
      AND j.state IN ('created', 'retry')
      AND j.start_after <= statement_timestamp()
      AND (_name IS NULL OR j.name = _name)
      AND (j.lease_expires_at IS NULL OR j.lease_expires_at <= now()
           OR (d.owner_epoch > 0 AND j.dag_owner_epoch IS DISTINCT FROM d.owner_epoch))
    ORDER BY r.ord
    FOR UPDATE OF j SKIP LOCKED
  ),
  upd AS (
    UPDATE {schema}.job j
    SET lease_owner      = _owner,
        lease_expires_at = now() + _ttl,
        lease_epoch      = j.lease_epoch + 1,
        dag_owner_epoch  = cand.owner_epoch
    FROM cand
    WHERE j.id = cand.id
      AND (cand.run_lease_expires_at IS NULL OR cand.run_lease_expires_at > clock_timestamp())
      AND j.state IN ('created', 'retry')
      AND j.start_after <= statement_timestamp()
      AND (_name IS NULL OR j.name = _name)
      AND (j.lease_expires_at IS NULL OR j.lease_expires_at <= now()
           OR (cand.owner_epoch > 0 AND j.dag_owner_epoch IS DISTINCT FROM cand.owner_epoch))
    RETURNING j.id, cand.ord
  )
  SELECT COALESCE(array_agg(id ORDER BY ord), '{}') FROM upd;
$$;

CREATE OR REPLACE FUNCTION {schema}.lease_jobs_by_id(
  _ids uuid[], _ttl interval DEFAULT '2 minutes',
  _owner text DEFAULT COALESCE(inet_client_addr()::text, 'unknown'), _name text DEFAULT NULL
) RETURNS uuid[] LANGUAGE sql AS $$
  SELECT {schema}.lease_jobs_by_id(_ids, _ttl, _owner, _name, false);
$$;
