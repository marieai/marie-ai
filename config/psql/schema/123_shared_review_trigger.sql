CREATE OR REPLACE TRIGGER event_review_completion
AFTER UPDATE OF status ON marie_runtime.hitl_request
FOR EACH ROW WHEN (NEW.status = 'completed' AND OLD.status IS DISTINCT FROM NEW.status)
EXECUTE FUNCTION {schema}.publish_event_review_completion();
