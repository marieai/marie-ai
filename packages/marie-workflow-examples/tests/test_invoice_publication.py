from uuid import uuid4

import pytest

pytest.importorskip('marie_workflow_examples')

from marie_workflow_examples.invoice.proposal import prepare, publish


def test_publication_replays_are_scoped_to_the_reviewed_revision():
    tenant = str(uuid4())
    invoice = {
        'document_id': 'd-7',
        'document_revision': 2,
        'invoice_number': '7',
        'total_minor_units': 9,
        'currency': 'EUR',
    }
    proposal = prepare(invoice, tenant=tenant, workspace=None)
    first = publish({**proposal, 'job_id': str(uuid4()), 'dag_id': str(uuid4())})
    replay = publish({**proposal, 'job_id': str(uuid4()), 'dag_id': str(uuid4())})
    assert first['publication_id'] == replay['publication_id']
    assert first['source_job_id'] != replay['source_job_id']
    for scope in (
        {'tenant': str(uuid4()), 'workspace': None},
        {'tenant': tenant, 'workspace': str(uuid4())},
    ):
        other = publish(
            {
                **prepare(invoice, **scope),
                'job_id': str(uuid4()),
                'dag_id': str(uuid4()),
            }
        )
        assert other['publication_id'] != first['publication_id']
    with pytest.raises(ValueError, match='digest mismatch'):
        publish(
            {
                **proposal,
                'note': 'Edited after review',
                'job_id': str(uuid4()),
                'dag_id': str(uuid4()),
            }
        )
