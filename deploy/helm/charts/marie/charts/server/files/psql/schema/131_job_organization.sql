-- Only authenticated records can establish legacy ownership. Never infer it
-- from user metadata, project ID or a client-supplied review payload.
ALTER TABLE {schema}.job_history ADD COLUMN IF NOT EXISTS organization_id uuid;
UPDATE {schema}.job j SET organization_id=d.event_organization_id
FROM {schema}.dag d WHERE j.dag_id=d.id AND j.organization_id IS NULL
    AND d.event_organization_id IS NOT NULL;
UPDATE {schema}.job j SET organization_id=s.organization_id
FROM {schema}.job_suspension s WHERE s.job_id=j.id AND s.id=j.current_suspension_id
    AND j.organization_id IS NULL;
DO $$
BEGIN
    IF EXISTS (SELECT FROM {schema}.job j JOIN {schema}.job_suspension s
               ON s.id=j.current_suspension_id AND s.job_id=j.id
               WHERE s.organization_id IS DISTINCT FROM j.organization_id) THEN
        RAISE EXCEPTION 'Conflicting organization on suspended job';
    END IF;
END $$;
