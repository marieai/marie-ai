// Use the repository's pinned AIMock installation; bind only a random loopback port.
import { createRequire } from 'node:module';

const require = createRequire(new URL('../../../../Dockerfiles/aimock/programmatic/package.json', import.meta.url));
const { LLMock } = require('@copilotkit/aimock');
const server = new LLMock({ host: '127.0.0.1', port: 0, strict: true });
server.addFixture({
  match: { toolName: 'publish_invoice_note', hasToolResult: false },
  response(request) {
    const invoice = JSON.stringify(request.messages);
    const amount = /Invoice total (\d+\.\d{2})/.exec(invoice)?.[1];
    if (!amount) throw new Error('Missing extracted invoice total');
    return { toolCalls: [{
      id: 'call_invoice', name: 'publish_invoice_note',
      arguments: JSON.stringify({ note: `Invoice total ${amount}` }),
    }] };
  },
});
server.onToolResult('call_invoice', (request) => ({
  content: JSON.stringify(request.messages.findLast((message) => message.role === 'tool').content),
}));
console.log(await server.start());
