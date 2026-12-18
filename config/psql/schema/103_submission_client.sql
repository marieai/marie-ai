-- The client directory is created by 102_shared_platform_registry.sql.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='marie_scheduler.submissions'::regclass
                   AND conname='submissions_client_id_fkey') THEN
        ALTER TABLE marie_scheduler.submissions ADD CONSTRAINT submissions_client_id_fkey
            FOREIGN KEY (client_id) REFERENCES marie_runtime.tenant(id) ON DELETE RESTRICT ON UPDATE CASCADE;
    END IF;
END $$;
