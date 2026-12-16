-- File: 085_suppress_dag_purge_events.sql
-- Description: Suppress per-DAG history and notifications during retention purge

DROP TRIGGER IF EXISTS dag_delete_trigger ON {schema}.dag;
CREATE TRIGGER dag_delete_trigger
AFTER DELETE ON {schema}.dag
FOR EACH ROW
WHEN (
    COALESCE(
        current_setting('{schema}.suppress_dag_delete_events', TRUE),
        'off'
    ) <> 'on'
)
EXECUTE FUNCTION {schema}.dag_history_trigger_func();

DROP TRIGGER IF EXISTS trg_dag_state_changed ON {schema}.dag;
CREATE TRIGGER trg_dag_state_changed
AFTER UPDATE OR DELETE ON {schema}.dag
FOR EACH ROW
WHEN (
    COALESCE(
        current_setting('{schema}.suppress_dag_delete_events', TRUE),
        'off'
    ) <> 'on'
)
EXECUTE FUNCTION {schema}.notify_dag_state_change();
