"""Entry point of the packaged invoice publication action."""

from collections.abc import Iterator

from marie_plugins.runtime import SessionFrame, error_frame, run, session_frame
from proposal import publish


def handle(request: dict) -> Iterator[SessionFrame]:
    session = request['session_id']
    payload = request['data']
    try:
        if payload['action'] != 'publish' or payload['agent_ref'] != 'invoice-note@v1':
            raise ValueError('Unknown invoice action')
        result = publish(payload['input'])
    except (KeyError, TypeError, ValueError) as error:
        yield error_frame(session, code='invalid_proposal', message=str(error))
        return
    yield session_frame(session, 'stream', {'job_output': result})
    yield session_frame(session, 'end', {})


if __name__ == '__main__':
    run(handle)
