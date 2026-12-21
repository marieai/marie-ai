-- A provider revision may rotate without changing the subject namespace.
CREATE TABLE IF NOT EXISTS marie_runtime.federated_identity (
    organization_id UUID NOT NULL,
    connection_id UUID NOT NULL,
    issuer TEXT NOT NULL,
    subject TEXT NOT NULL,
    user_id UUID NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (organization_id, connection_id, issuer, subject),
    UNIQUE (organization_id, connection_id, user_id),
    FOREIGN KEY (organization_id, user_id)
        REFERENCES marie_runtime.organization_membership(organization_id, user_id) ON DELETE CASCADE
);
