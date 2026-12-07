DROP FUNCTION IF EXISTS {schema}.claim_expired_run_leases(integer);

CREATE OR REPLACE FUNCTION {schema}.claim_expired_run_leases(
  _queue_names text[],
  _limit int
)
RETURNS TABLE (
  id uuid,
  name text,
  dag_id uuid,
  previous_state text,
  retry_count int,
  retry_limit int,
  retry_delay int,
  retry_backoff boolean,
  start_after timestamptz,
  run_owner text,
  run_attempt_id uuid,
  run_lease_expires_at timestamptz
)
LANGUAGE sql
AS $$
  SELECT
    j.id,
    j.name,
    j.dag_id,
    j.state::text AS previous_state,
    j.retry_count,
    j.retry_limit,
    j.retry_delay,
    j.retry_backoff,
    j.start_after,
    j.run_owner,
    j.run_attempt_id,
    j.run_lease_expires_at
  FROM {schema}.job j
  WHERE j.state = 'active'
    AND j.policy IS DISTINCT FROM 'durable_invoice_review'
    AND (_queue_names IS NULL OR (
        array_ndims(_queue_names) = 1
        AND cardinality(_queue_names) > 0
        AND NOT EXISTS (SELECT 1 FROM unnest(_queue_names) queue_name
                        WHERE queue_name IS NULL OR queue_name = '')
        AND j.name = ANY(_queue_names)
    ))
    AND j.run_owner IS NOT NULL
    AND j.run_attempt_id IS NOT NULL
    AND j.run_lease_expires_at IS NOT NULL
    AND j.run_lease_expires_at <= now()
  ORDER BY j.run_lease_expires_at, j.id
  LIMIT GREATEST(0, _limit)
  FOR UPDATE OF j SKIP LOCKED;
$$;
