"""Schedule admitted graph and swarm visits inside a single leased guest."""

from __future__ import annotations

import json
from time import monotonic, time
from typing import TYPE_CHECKING
from uuid import uuid5

from marie.agent_composition import GraphPlan, SwarmPlan, build_composition
from psycopg.types.json import Jsonb

from deploy.marie_sandbox.protocol import bounded_text
from deploy.marie_sandbox.tool_contract import ToolChannel, valid_tool_frame
from marie.executor.agent.repository_review import ReviewPending, ToolReview, _pending
from marie.executor.agent.repository_specialists import Segment, SpecialistRun

if TYPE_CHECKING:
    from marie.executor.agent.sandbox_worker import AttemptWorker


class CompositionRun(SpecialistRun):
    def __init__(
        self, worker: AttemptWorker, review: ToolReview, request: dict, metadata: dict
    ) -> None:
        super().__init__(worker, review, request, metadata)
        self.spec = review.bundle['composition']
        self.roster = {
            m['path'][0]: m for m in review.bundle['members'] if len(m['path']) == 1
        }
        self.plan = build_composition(
            [dict(m, id=k) for k, m in self.roster.items()],
            self.spec,
            outputs={k: m['model']['output'] for k, m in self.roster.items()},
            seconds=review.item.binding.timeout_seconds,
        )
        self.state = review.composition or {
            'visits': [],
            'elapsed': 0,
            'memberElapsed': 0,
        }
        review.composition = self.state
        self.sibling: Segment | None = None
        self.pair: list[dict] = []
        self.answer: str | None = None
        self.member_outputs: list[dict] = []
        self.tool_outputs: list[dict] = []
        self.start_time = self.visit_time = monotonic()
        self.timeout_reason = 'timeout'
        self.reason = 'failed'

    async def record(self, reason: str) -> None:
        c = self.review.claim
        visits = self.state['visits']
        swarm = isinstance(self.plan, SwarmPlan)
        summary = {
            'kind': self.spec['kind'],
            'visits': visits,
            'stopReason': reason,
            'transfers': max(0, len(visits) - 1) if swarm else 0,
        }
        if swarm:
            summary['limits'] = self.spec
        span = self.activities[0].invocation
        span.set_attributes(
            {
                'marie.composition': self.spec['kind'],
                'marie.stop_reason': reason,
                'marie.transfers': summary['transfers'],
                'marie.visits': len(visits),
            }
        )
        if swarm:
            span.set_attribute('marie.swarm_limits', json.dumps(self.plan.options))
        schema = self.worker.lifecycle.s
        async with self.worker.pool.acquire() as tx, tx.transaction():
            saved = await tx.fetchval(
                f"""UPDATE {schema}.job SET data=jsonb_set(data,'{{metadata,agent_composition_run}}',%s)
                WHERE id=%s AND run_owner=%s AND run_attempt_id=%s AND organization_id=%s
                  AND state='active' AND run_lease_expires_at>clock_timestamp() RETURNING true""",
                Jsonb(summary),
                c.job_id,
                c.run_owner,
                c.run_attempt_id,
                c.organization_id,
            )
            if saved:
                await tx.execute(
                    f"""UPDATE {schema}.job_attempt SET metadata=jsonb_set(metadata,'{{agent_composition_run}}',%s)
                    WHERE job_id=%s AND run_attempt_id=%s AND run_owner=%s""",
                    Jsonb(summary),
                    c.job_id,
                    c.run_attempt_id,
                    c.run_owner,
                )
            elif reason in ('running', 'completed', 'waiting'):
                raise PermissionError('Lost composition claim')

    def remaining(self) -> float:
        now = monotonic()
        total = self.spec['timeout'] - self.state['elapsed'] - (now - self.start_time)
        member = (
            self.spec['memberTimeout']
            - self.state['memberElapsed']
            - (now - self.visit_time)
        )
        self.timeout_reason = (
            'timeout'
            if self.spec['timeout'] == self.spec['memberTimeout'] or total <= member
            else 'memberTimeout'
        )
        return min(total, member)

    async def finish(self, reason: str) -> None:
        if reason == 'waiting':
            now = monotonic()
            self.state['elapsed'] += now - self.start_time
            self.state['memberElapsed'] += now - self.visit_time
        if reason == 'timeout' and isinstance(self.plan, SwarmPlan):
            self.remaining()
            reason = self.timeout_reason
        await self.record(self.reason if self.reason != 'failed' else reason)

    def _task(self, k: str, evidence: dict) -> str:
        inputs = {self.roster[key]['name']: value for key, value in evidence.items()}
        task = {'responsibility': self.roster[k]['description'], 'evidence': inputs}
        if isinstance(self.plan, SwarmPlan) or k in self.spec['inputs']:
            task['request'] = self.root['task']
            if self.root.get('session') and self.root['session'] != 'null':
                task['history'] = json.loads(self.root['session'])['data']['messages']
        if isinstance(self.plan, SwarmPlan):
            task['roster'] = {m['name']: m['description'] for m in self.roster.values()}
        return bounded_text(json.dumps(task, ensure_ascii=False))

    async def dispatch(self, call: str, tool: str, arguments: dict) -> dict | str:
        visit = self.review.visit_id
        result = await super().dispatch(call, tool, arguments)
        # Box receipts do not contain the tool's output. Never store the permit.
        if 'session' in self.root and not (
            isinstance(result, dict) and result.get('executeInBox')
        ):
            grant = next(g for g in self.review.grants if g['toolId'] == tool)
            self.tool_outputs.append(
                {
                    'visitId': visit,
                    'callId': call,
                    'name': grant['binding'],
                    # Search details are captured under the worker privacy policy.
                    'input': {} if grant['binding'] == 'web_search' else arguments,
                    'output': {} if grant['binding'] == 'web_search' else result,
                    'success': not (isinstance(result, dict) and 'error' in result),
                }
            )
        return result

    def _member_output(self, visit: dict, text: str) -> None:
        if 'session' in self.root:
            task = json.loads(visit['task'])
            task.pop('history', None)
            self.member_outputs.append(
                {'visitId': visit['id'], 'input': task, 'output': text}
            )

    async def _segment(self, continuation: dict | None = None) -> Segment:
        payload, files = await super()._segment(continuation)
        if (
            isinstance(self.plan, SwarmPlan)
            and len(self.review.visits) == 1
            and len(self.roster) > 1
        ):
            request = json.loads(payload)
            k = self.review.member['path'][0]
            request['tools'].append(
                {
                    'name': 'handoff_to_agent',
                    'toolId': k,
                    'description': 'Transfer this task to another member. Include your findings and the next task.',
                    'inputSchema': {
                        'type': 'object',
                        'properties': {
                            'agent_name': {
                                'type': 'string',
                                'enum': [
                                    m['name']
                                    for key, m in self.roster.items()
                                    if key != k
                                ],
                            },
                            'message': {'type': 'string'},
                        },
                        'required': ['agent_name', 'message'],
                        'additionalProperties': False,
                    },
                }
            )
            payload = json.dumps(request, ensure_ascii=False).encode()
        return payload, files

    async def _launch(self, k: str, inputs: dict) -> Segment:
        visits = self.state['visits']
        ident = str(uuid5(self.review.claim.job_id, f"visit/{len(visits)}/{k}"))
        self.state['active'] = {
            'memberId': k,
            'id': ident,
            'task': self._task(k, inputs),
            'call': ident,
        }
        self.review.restore_member()
        if isinstance(self.plan, GraphPlan) and self.plan.nodes[k].get('review'):
            raise ReviewPending({'memberStart': ident}, self.review)
        return await self._begin()

    async def _begin(self) -> Segment:
        k = self.review.member['path'][0]
        self.visit_time = monotonic()
        self.state['memberElapsed'] = 0
        self.state['visits'].append(
            {
                'id': k,
                'name': self.roster[k]['name'],
                'visitId': self.review.visit_id,
                'startedAtMs': round(time() * 1000),
            }
        )
        self._start_visit(self.review.visits[0], False, direct=True)
        self.activity.invocation.set_attribute(
            'marie.visit_number', len(self.state['visits'])
        )
        return await self._segment()

    def _independent(self, k: str) -> bool:
        return (
            not self.review.board
            and not self.plan.nodes[k].get('review')
            and not self.roster[k]['grants']
            and not any(m['path'][:-1] == [k] for m in self.review.bundle['members'])
            and not any('maxReturns' in e for e in self.plan.outgoing[k].values())
        )

    async def _graph_step(self) -> Segment | None:
        ready = self.plan.ready(self.state)
        if not ready:
            result = self.state['results'].get(self.spec['result'])
            if result is None:
                raise ValueError('No active route to graph result')
            self.answer = result['text']
            return None
        first, *others = ready
        payload, files = await self._launch(first, ready[first])
        # A checkpoint must always correspond to exactly one outstanding visit.
        if (
            others
            # The local VM has one model relay, bound to a single participant.
            and not getattr(self.worker.provider, 'complete', None)
            and self._independent(first)
            and self._independent(others[0])
            and others[0] not in self.plan.descendants[first]
        ):
            self.pair = [self.review.visits.pop()]
            self.sibling = await self._launch(others[0], ready[others[0]])
            self.pair.append(self.review.visits.pop())
            request = json.loads(payload)
            request['participant']['parallel'] = 'yes'
            payload = json.dumps(request, ensure_ascii=False).encode()
        return payload, files

    async def start(self, continuation: dict | None) -> tuple[bytes, ToolChannel]:
        if continuation and 'memberStart' in continuation['snapshot']:
            if not continuation['approved']:
                self.reason = 'rejected'
                raise PermissionError('Member start rejected')
            async with self.worker.pool.acquire() as tx, tx.transaction():
                if not await self.worker.lifecycle.store.revalidate(
                    tx, self.review.item.claim
                ):
                    raise PermissionError('Member approval lost its claim')
                await self.review.consume(
                    tx, self.review.visit_id, self.review.member['path'][0], {}
                )
            segment = await self._begin()
        elif continuation:
            for i, visit in enumerate(self.review.visits):
                self._start_visit(visit, True, direct=i == 0)
            if not continuation['approved']:
                self.activity.reject()
            segment = await self._segment(continuation)
        elif isinstance(self.plan, SwarmPlan):
            segment = await self._launch(self.spec['entry'], {})
        else:
            segment = await self._graph_step()
        payload, package = segment
        await self.record('running')
        return payload, ToolChannel(
            self.dispatch,
            self.observe,
            self.advance,
            package,
            complete=self._result,
            sibling=lambda: self.sibling,
            remaining=self.remaining if isinstance(self.plan, SwarmPlan) else None,
        )

    def _finish_visit(self, state: str, index: int = -1) -> None:
        activity = self.activities[index]
        if (
            self.review.composition
            and '/' not in activity.attributes['marie.member_path']
        ):
            for visit in reversed(self.state['visits']):
                if visit['visitId'] == activity.attributes['marie.visit_id']:
                    if 'startedAtMs' in visit:
                        visit['durationMs'] = max(
                            0, round(time() * 1000) - visit['startedAtMs']
                        )
                    break
        usage = activity.usage
        if usage:
            self.activities[0].observe({'usage': usage}, rollup=True)
        super()._finish_visit(state, index)

    def _complete(self, visit: dict, event: dict) -> None:
        from marie.executor.agent.sandbox_worker import _structured_answer

        member = visit['member']
        if (
            event.keys() != {'manifest_digest', 'text'}
            or event['manifest_digest'] != member['manifestDigest']
        ):
            raise PermissionError('Unexpected composition result')
        text = bounded_text(event['text'])
        self._member_output(visit, text)
        output = member['model']['output']
        value = (
            _structured_answer(output['schema'], text)
            if isinstance(output, dict)
            else {}
        )
        if isinstance(self.plan, GraphPlan):
            self.plan.complete(self.state, member['path'][0], text, value)
        else:
            self.answer = text
        self._finish_visit('result', 1)

    async def _handoff(self, event: dict) -> Segment:
        _, call = _pending(event['checkpoint'], 'marie:handoff')
        args = call['input']
        if call['name'] != 'handoff_to_agent' or args.keys() != {
            'agent_name',
            'message',
        }:
            raise ValueError('Invalid handoff')
        message = bounded_text(args['message'])
        self._member_output(self.review.visits[-1], message)
        source = self.review.member['path'][0]
        (target,) = [
            k
            for k, m in self.roster.items()
            if m['name'] == args['agent_name'] and k != source
        ]
        self.observe({'usage': event['usage']})
        self.activity.invocation.add_event('agent.handoff', {'marie.target': target})
        self._finish_visit('result')
        self.review.visits.pop()
        stop = self.plan.stop_reason([v['id'] for v in self.state['visits']])
        if stop:
            self.reason = stop
            raise ValueError(f'Swarm stopped by {stop}')
        following = await self._launch(target, {source: message})
        await self.record('running')
        return following

    async def advance(self, event: dict) -> Segment | None:
        if self.activity.pending:
            raise PermissionError('Missing member tool receipt')
        if self.pair:
            if event.keys() != {'branches'} or len(event['branches']) != 2:
                raise ValueError('Invalid parallel response')
            for visit, branch in zip(self.pair, event['branches'], strict=True):
                usage = {'usage': branch.pop('usage', {})}
                if not valid_tool_frame(usage):
                    raise ValueError('Invalid branch usage')
                self.activities[1].observe(usage)
                self._complete(visit, branch)
            self.pair = []
            self.sibling = None
        elif len(self.review.visits) > 1:
            return await super().advance(event)
        elif 'checkpoint' in event:
            (interrupt,) = event['checkpoint']['data']['interrupt_state'][
                'interrupts'
            ].values()
            if (
                isinstance(self.plan, SwarmPlan)
                and interrupt['name'] == 'marie:handoff'
            ):
                return await self._handoff(event)
            return await super().advance(event)
        else:
            self._complete(self.review.visits.pop(), event)
        if not isinstance(self.plan, GraphPlan):
            return None
        following = await self._graph_step()
        if following is not None:
            await self.record('running')
        return following

    def _result(self) -> bytes:
        text = bounded_text(self.answer)
        if 'session' in self.root:
            text = json.dumps(
                {
                    'scope': 'agent',
                    'schema_version': '1.0',
                    'data': {
                        'messages': [
                            {'role': 'user', 'content': [{'text': self.root['task']}]},
                            {'role': 'assistant', 'content': [{'text': text}]},
                        ]
                    },
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {'manifest_digest': self.review.bundle['rootDigest'], 'text': text},
            ensure_ascii=False,
        ).encode()
