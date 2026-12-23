"""Synthetic endpoints installed exclusively in the disposable KVM canary profile."""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from deploy.marie_sandbox.guest import main


class SyntheticHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args: object) -> None:
        pass

    def _send(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != '/health':
            self.send_error(404)
            return
        self._send(b'ready')

    def do_POST(self) -> None:
        size = int(self.headers.get('Content-Length', '0'))
        if self.path != '/v1/chat/completions' or not 0 < size < 65536:
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(size))
        if 'Hold this canary model call for cancellation' in str(body.get('messages')):
            time.sleep(30)
        choice = {
            'index': 0,
            'finish_reason': 'stop',
            'message': {'role': 'assistant', 'content': 'canary passed'},
        }
        if (
            body.get('tools')
            and body['tools'][0]['function']['name'] == 'publish_invoice_note'
        ):
            if body['model'] != 'invoice-test' or 'Invoice total 119.25' not in str(
                body['messages']
            ):
                self.send_error(403)
                return
            completed = [
                m['tool_call_id'] for m in body['messages'] if m['role'] == 'tool'
            ]
            if 'call_second' in completed:
                choice['message']['content'] = (
                    'Both invoice review decisions were processed.'
                )
            else:
                call, note = (
                    ('call_second', 'Second invoice review')
                    if completed
                    else ('call_first', 'Invoice total 119.25')
                )
                choice = {
                    'index': 0,
                    'finish_reason': 'tool_calls',
                    'message': {
                        'role': 'assistant',
                        'content': None,
                        'tool_calls': [
                            {
                                'type': 'function',
                                'id': call,
                                'function': {
                                    'name': 'publish_invoice_note',
                                    'arguments': json.dumps({'note': note}),
                                },
                            }
                        ],
                    },
                }
        elif body['model'] == 'structured-canary':
            expected_schema = {
                'type': 'object',
                'properties': {
                    'count': {'type': 'integer'},
                    'status': {'type': ['string', 'null'], 'enum': ['ready', None]},
                },
                'required': ['count', 'status'],
                'additionalProperties': False,
            }
            if (
                body.get('reasoning_effort') != 'low'
                or body.get('verbosity') != 'high'
                or 'temperature' in body
                or body.get('response_format')
                != {
                    'type': 'json_schema',
                    'json_schema': {
                        'name': 'ReceiptCount',
                        'strict': True,
                        'schema': expected_schema,
                    },
                }
            ):
                self.send_error(422)
                return
            choice['message']['content'] = (
                '{"count":"wrong","status":null}'
                if 'invalid canary' in str(body['messages'])
                else '{"count":4294967297,"status":null}'
            )
        elif body['model'] != 'deployment-model' or 'canary' not in str(
            body['messages']
        ):
            self.send_error(403)
            return
        prompts = str(
            [m.get('content') for m in body['messages'] if m['role'] == 'user']
        )
        if 'revision canary' in prompts:
            if body['model'] == 'structured-canary':
                count = 2 if 'corrected draft' in prompts else 1
                choice['message']['content'] = json.dumps(
                    {'count': count, 'status': None}
                )
            else:
                choice['message']['content'] = (
                    'corrected draft' if 'count' in prompts else 'initial draft'
                )
        elif 'parallel canary' in prompts:
            if 'slow branch' in prompts:
                time.sleep(0.6)
                choice['message']['content'] = 'first finding'
            elif 'fast branch' in prompts:
                choice['message']['content'] = 'second finding'
            elif 'first finding' not in prompts or 'second finding' not in prompts:
                self.send_error(422)
                return
        elif 'swarm canary' in prompts:
            if 'returned findings' not in prompts:
                back = 'initial handoff' in prompts
                choice.update(
                    finish_reason='tool_calls',
                    message={
                        'role': 'assistant',
                        'content': None,
                        'tool_calls': [
                            {
                                'id': 'handoff',
                                'type': 'function',
                                'function': {
                                    'name': 'handoff_to_agent',
                                    'arguments': json.dumps(
                                        {
                                            'agent_name': 'Researcher'
                                            if back
                                            else 'Coder',
                                            'message': 'returned findings'
                                            if back
                                            else 'initial handoff',
                                        }
                                    ),
                                },
                            }
                        ],
                    },
                )
        elif 'scratch canary' in prompts:
            replies = [m['content'] for m in body['messages'] if m['role'] == 'tool']
            names = {t['function']['name'] for t in body.get('tools', [])}
            child = 'scratch canary child' in prompts
            path = {'path': 'private.txt'}
            if child:
                if names != {'file_read'} or 'parent-only' in str(body['messages']):
                    self.send_error(422)
                    return
                steps = [('file_read', path)]
                checks = ['File not found']
            else:
                (delegate,) = names - {'file_write', 'file_read'}
                steps = [
                    ('file_write', {**path, 'content': 'parent-only'}),
                    (delegate, {'task': 'scratch canary child'}),
                    ('file_read', path),
                ]
                checks = ['bytes_written', 'isolated', 'parent-only']
            if any(checks[i] not in str(reply) for i, reply in enumerate(replies)):
                self.send_error(422)
                return
            if len(replies) == len(steps):
                choice['message']['content'] = (
                    'isolated' if child else 'Workspace preserved'
                )
            else:
                name, args = steps[len(replies)]
                choice.update(
                    finish_reason='tool_calls',
                    message={
                        'role': 'assistant',
                        'content': None,
                        'tool_calls': [
                            {
                                'type': 'function',
                                'id': f'scratch_{len(replies)}',
                                'function': {
                                    'name': name,
                                    'arguments': json.dumps(args),
                                },
                            }
                        ],
                    },
                )
        elif 'delegate canary' in prompts:
            tools = [t['function'] for t in body.get('tools', [])]
            if (
                len(tools) != 1
                or not tools[0]['name'].startswith('ask_')
                or 'Look up receiving records' not in tools[0]['description']
            ):
                self.send_error(422)
                return
            replies = [m['content'] for m in body['messages'] if m['role'] == 'tool']
            count = 0 if 'zero' in prompts else 2 if 'twice' in prompts else 1
            reviewing = 'review canary' in prompts
            expected = ['canary passed'] if reviewing else ['evidence 1', 'evidence 2']
            if replies != expected[: len(replies)]:
                self.send_error(422)
                return
            if len(replies) < count:
                number = len(replies) + 1
                task = (
                    'library canary approve review canary'
                    if reviewing
                    else f'lookup canary {number}'
                )
                if 'cancel child' in prompts:
                    task = 'Hold this canary model call for cancellation'
                choice['finish_reason'] = 'tool_calls'
                choice['message'] = {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        {
                            'type': 'function',
                            'id': f'visit_{number}',
                            'function': {
                                'name': tools[0]['name'],
                                'arguments': json.dumps({'task': task}),
                            },
                        }
                    ],
                }
            else:
                choice['message']['content'] = (
                    'Parent received ' + ', '.join(replies) if replies else 'No lookup'
                )
        elif 'lookup canary' in prompts:
            if body.get('tools') or 'private parent' in str(body['messages']):
                self.send_error(422)
                return
            choice['message']['content'] = (
                'evidence 2' if 'lookup canary 2' in prompts else 'evidence 1'
            )
        elif 'workspace canary' in prompts or 'managed web canary' in prompts:
            path = {'path': 'report.txt'}
            steps = [
                ('file_write', {**path, 'content': 'before'}, {'bytes_written': 6}),
                (
                    'file_edit',
                    {**path, 'old_text': 'before', 'new_text': 'after'},
                    {'replacements': 1},
                ),
                ('file_read', path, {'content': 'after'}),
            ]
            if 'managed web canary' in prompts:
                page = 'https://strandsagents.com/docs/user-guide/harness/tools/web-access/'
                steps = [
                    ('web_search', {'query': 'Strands Agents SDK documentation', 'max_results': 1}, {}),
                    ('web_fetch', {'url': page}, {'url': page}),
                ]
            elif 'without shell' not in prompts:
                steps.append(
                    (
                        'shell',
                        {'command': 'echo guest-ok'},
                        {'stdout': 'guest-ok\n', 'return_code': 0},
                    )
                )
            names = {item['function']['name'] for item in body.get('tools', [])}
            replies = [m for m in body['messages'] if m['role'] == 'tool']
            if names != {step[0] for step in steps} or len(replies) > len(steps):
                self.send_error(422)
                return
            if replies:
                expected = steps[len(replies) - 1][2]
                try:
                    result = json.loads(replies[-1]['content'])
                    if 'managed web canary' in prompts:
                        if len(replies) == 1 and not result.get('results'):
                            raise ValueError
                        if len(replies) == 2 and 'Strands' not in result.get('text', ''):
                            raise ValueError
                    if any(result.get(k) != v for k, v in expected.items()):
                        raise ValueError
                except (ValueError, TypeError, AttributeError):
                    choice['message']['content'] = (
                        f'Unexpected workspace result at step {len(replies)}'
                    )
                    steps = []
            if len(replies) < len(steps):
                name, arguments, _ = steps[len(replies)]
                choice['finish_reason'] = 'tool_calls'
                choice['message'] = {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        {
                            'type': 'function',
                            'id': f'call_{name}',
                            'function': {
                                'name': name,
                                'arguments': json.dumps(arguments),
                            },
                        }
                    ],
                }
        elif 'library canary' in prompts:
            if 'private parent' in str(body['messages']):
                self.send_error(422)
                return
            list_types = 'list node types' in prompts
            name = 'get_node_types' if list_types else 'get_node_defaults'
            arguments = {} if list_types else {'method': 'BRANCH'}
            if [
                item['function']['name']
                for item in body.get('tools', [])
                if item['function']['name'] != 'handoff_to_agent'
            ] != [name]:
                self.send_error(422)
                return
            replies = [m for m in body['messages'] if m['role'] == 'tool']
            # Make the session recover from a schema error before its real lookup.
            correct_retry = (
                not list_types
                and len(replies) == 1
                and 'Invalid arguments' in str(replies[0]['content'])
            )
            changed = 'change review canary' in prompts and len(replies) == 1
            if changed:
                if 'reviewer rejected' not in str(replies[0]['content']):
                    self.send_error(422)
                    return
                arguments = {'method': 'NOOP'}
            if not replies or correct_retry or changed:
                invalid = (
                    not list_types and not replies and 'review canary' not in prompts
                )
                choice = {
                    'index': 0,
                    'finish_reason': 'tool_calls',
                    'message': {
                        'role': 'assistant',
                        'content': None,
                        'tool_calls': [
                            {
                                'type': 'function',
                                'id': 'changed_call'
                                if changed
                                else ('canary_bad_input' if invalid else 'canary_call'),
                                'function': {
                                    'name': name,
                                    'arguments': json.dumps(
                                        {} if invalid else arguments
                                    ),
                                },
                            }
                        ],
                    },
                }
            elif 'change review canary' in prompts:
                if 'noop' not in str(replies[-1]['content']):
                    self.send_error(422)
                    return
            elif 'reject review canary' in prompts:
                if 'reviewer rejected' not in str(replies[-1]['content']):
                    self.send_error(422)
                    return
            elif ('START_END' if list_types else 'first_match') not in str(
                replies[-1]['content']
            ):
                self.send_error(422)
                return
        self._send(
            json.dumps(
                {
                    'id': 'synthetic',
                    'object': 'chat.completion',
                    'created': 1,
                    'model': body['model'],
                    'choices': [choice],
                    'usage': {
                        'prompt_tokens': 1,
                        'completion_tokens': 2,
                        'total_tokens': 3,
                    },
                }
            ).encode()
        )


if __name__ == '__main__':
    with ThreadingHTTPServer(('127.0.0.1', 8765), SyntheticHandler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        main()
