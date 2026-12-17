CREATE OR REPLACE FUNCTION {schema}.notify_dag_state_change() RETURNS trigger AS $$
DECLARE
    payload jsonb;
BEGIN
    IF TG_OP = 'DELETE' THEN
        payload := jsonb_build_object('dag_id', OLD.id, 'op', TG_OP);
    ELSIF NEW.state IS DISTINCT FROM OLD.state THEN
        payload := jsonb_build_object('dag_id', NEW.id, 'state', NEW.state, 'op', TG_OP);
    ELSE
        RETURN NULL;
    END IF;
    PERFORM pg_notify('dag_state_changed', payload::text);
    RETURN NULL;
END;
$$ LANGUAGE plpgsql;

-- Create trigger for UPDATE and DELETE on dag table
DROP TRIGGER IF EXISTS trg_dag_state_changed ON  {schema}.dag;

CREATE TRIGGER trg_dag_state_changed
AFTER UPDATE OR DELETE ON {schema}.dag
FOR EACH ROW
EXECUTE FUNCTION {schema}.notify_dag_state_change();
