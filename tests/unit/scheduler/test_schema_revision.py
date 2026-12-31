from pathlib import Path

from marie.scheduler.repository.async_job_repository import SCHEDULER_SCHEMA_VERSION


def test_scheduler_revision_matches_runtime_and_hosted_chart() -> None:
    root = Path(__file__).parents[3]
    for directory in (
        root / 'config/psql/schema',
        root / 'deploy/helm/charts/marie/charts/server/files/psql/schema',
    ):
        latest = max(int(p.name[:3]) for p in directory.glob('[0-9][0-9][0-9]_*.sql'))
        assert SCHEDULER_SCHEMA_VERSION == latest, directory
