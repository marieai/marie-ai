from pathlib import Path

from marie.scheduler.repository.plans import mark_as_active_dags
from marie.scheduler.services.dag_management_service import DAGManagementService
from tests.unit.scheduler.test_dispatch_confirmation_race import build_work_item


def test_hydration_converter_preserves_supplied_attempt_identity() -> None:
    work = build_work_item()
    payload = work.model_dump()
    payload.update(
        run_owner="scheduler-owner",
        run_attempt_id="00000000-0000-0000-0000-000000000001",
    )
    hydrated = DAGManagementService._work_info_from_hydrated_job(work.dag_id, payload)
    assert hydrated.run_owner == payload["run_owner"]
    assert hydrated.run_attempt_id == payload["run_attempt_id"]


def test_hydration_discovers_only_recoverable_dag_states() -> None:
    project_root = Path(__file__).parents[3]
    sql = (
        project_root / "config/psql/schema/lease/008_hydrate_frontier.sql"
    ).read_text()

    assert "d.state IN ('created', 'active')" in sql
    assert "j.state IN ('created', 'retry')" in sql
    assert "blocker.dag_id = d.id" in sql
    assert "blocker.state::text IN ('failed', 'expired', 'cancelled')" in sql


def test_dag_activation_rechecks_recoverable_state_under_lock() -> None:
    query = mark_as_active_dags(
        "marie_scheduler",
        ["00000000-0000-0000-0000-000000000001"],
        subscribed_queues=None,
    )

    assert query.count("state IN ('created', 'active')") == 2
    assert "FOR UPDATE" in query
