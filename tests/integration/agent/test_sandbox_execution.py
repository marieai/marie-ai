"""An obsolete direct Box socket cannot bypass scheduled sandbox admission."""

import pytest
from pydantic import ValidationError

from marie.executor.agent import AgentExecutor


def test_socket_configuration_requires_migration_to_a_release(tmp_path) -> None:
    with pytest.raises(ValidationError, match='socket'):
        AgentExecutor(
            sandbox={
                'runtime': {'provider': 'self_hosted', 'socket': tmp_path / 'box.sock'},
                'database_dsn_env': 'TEST_SCHEDULER_DSN',
            }
        )
