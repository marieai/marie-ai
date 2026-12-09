import { createRequire } from 'node:module';

const require = createRequire(new URL('../../../../Dockerfiles/aimock/programmatic/package.json', import.meta.url));
const { LLMock } = require('@copilotkit/aimock');
const server = new LLMock({ host: '127.0.0.1', port: 0, strict: true });
server.addFixture({
  match: { toolName: 'publish_invoice_note', hasToolResult: false },
  response(request) {
    if (!JSON.stringify(request.messages).includes('Invoice total 119.25')) throw new Error('Missing extracted invoice');
    return { toolCalls: [{ id: 'call_first', name: 'publish_invoice_note', arguments: JSON.stringify({ note: 'Invoice total 119.25' }) }] };
  },
});
server.onToolResult('call_first', () => ({
  toolCalls: [{ id: 'call_second', name: 'publish_invoice_note', arguments: JSON.stringify({ note: 'Second invoice review' }) }],
}));
server.onToolResult('call_second', () => ({ content: 'Both invoice review decisions were processed.' }));
console.log(await server.start());
