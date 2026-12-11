-- Initial installation only. insert_version commits in the same transaction.
-- Leave externally provisioned fabrics and their pools under operator control.
WITH seeded AS (
    INSERT INTO {schema}.llm_queue_fabric_config
        (fabric_group_id, policy, total_concurrent_dispatch, metadata)
    VALUES ('default', 'drr', 4, '{
        "llm_dispatch": {
            "schema_version": 1,
            "endpoint_groups": [{
                "group_id": "primary", "revision": "r1",
                "replicas": [{
                    "replica_id": "primary-1", "base_url": "http://127.0.0.1:4010/v1",
                    "allow_loopback": true, "execution_limit": 4, "execution_bytes": 67108864
                }]
            }],
            "limits": {"max_execution_items": 4, "max_execution_bytes": 67108864}
        }
    }'::jsonb)
    ON CONFLICT (fabric_group_id) DO NOTHING
    RETURNING fabric_group_id
)
INSERT INTO {schema}.llm_queue_pool (
    fabric_group_id, pool_id, display_name, quantum, min_concurrent,
    max_concurrent, max_burst_per_visit, sort_order, metadata
)
SELECT seeded.fabric_group_id, preset.pool_id, preset.display_name, preset.quantum,
       preset.min_concurrent, 4, preset.max_burst_per_visit, preset.sort_order,
       jsonb_build_object(
           'preset', 'document_size',
           'llm_dispatch', jsonb_build_object(
               'schema_version', 1, 'endpoint_group_id', 'primary',
               'revision', 'r1', 'execution_bytes', 67108864
           ),
           'admission', jsonb_build_object(
               'schema_version', 1, 'priority', preset.priority,
               'accepting', true, 'match', preset.match
           )
       ) || CASE WHEN preset.pool_id = 'default'
                 THEN '{"role":"catch_all"}'::jsonb ELSE '{}'::jsonb END
FROM seeded CROSS JOIN (VALUES
    ('default', 'Default', 1, 0, NULL::integer, 0, 1000000, '{}'::jsonb),
    ('document-small', 'Document Small', 4, 1, 2, 20, 10,
     '{"document.effective_page_count":{"gte":1,"lte":4}}'::jsonb),
    ('document-medium', 'Document Medium', 2, 1, 1, 30, 20,
     '{"document.effective_page_count":{"gte":5,"lte":16}}'::jsonb),
    ('document-large', 'Document Large', 1, 0, 1, 40, 30,
     '{"document.effective_page_count":{"gte":17}}'::jsonb)
) AS preset(pool_id, display_name, quantum, min_concurrent, max_burst_per_visit,
            sort_order, priority, match);
