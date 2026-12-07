-- Keep object-store GC scoped to this scheduler, including after backup restore.
CREATE TABLE IF NOT EXISTS {schema}.invoice_storage_namespace (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    namespace_id uuid NOT NULL DEFAULT gen_random_uuid() UNIQUE
);
INSERT INTO {schema}.invoice_storage_namespace(singleton) VALUES (true)
ON CONFLICT (singleton) DO NOTHING;
