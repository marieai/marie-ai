import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [checkout, requestId, userId, decision, organizationId] = process.argv.slice(2);
assert.ok(checkout && requestId && userId && decision && organizationId);
const load = (path: string) => import(pathToFileURL(resolve(checkout, path)).href);
const require = createRequire(resolve(checkout, 'packages/api/package.json'));
const express = require('express');
const { Container } = await load('packages/@marie/di/dist/index.js');
const { DatabaseService, HitlRequestRepository } = await load('packages/@marie/db/dist/index.js');
const { HitlCompletionService } = await load('packages/api/src/server/services/hitl-completion.service.ts');
const { HitlWaitpointService } = await load('packages/api/src/server/services/hitl-waitpoint.service.ts');
const { createHitlWaitpointRoutes } = await load('packages/api/src/server/http/hitl-waitpoints.ts');

process.env.HITL_WAITPOINT_SECRET = randomBytes(32).toString('hex');
const database = new DatabaseService();
const repository = new HitlRequestRepository(database);
const waitpoint = new HitlWaitpointService(repository);
Container.set(HitlCompletionService, new HitlCompletionService(repository));
Container.set(HitlWaitpointService, waitpoint);
const app = express();
app.use(createHitlWaitpointRoutes());
const server = app.listen(0, '127.0.0.1');

try {
  await once(server, 'listening');
  const manifest = await waitpoint.createManifest(requestId, {
    organizationId, userId, userName: 'Fixture reviewer', userEmail: 'reviewer@example.invalid',
  });
  const url = `http://127.0.0.1:${server.address().port}/waitpoints/${requestId}/complete`;
  const vote = (value: string, token: string | null = manifest.publicAccessToken) => fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({ decision: value }),
  });
  assert.equal((await vote(decision, null)).status, 401);
  const parts = manifest.publicAccessToken.split('.');
  parts[2] = (parts[2][0] === 'a' ? 'b' : 'a') + parts[2].slice(1);
  assert.equal((await vote(decision, parts.join('.'))).status, 401);
  assert.equal((await vote('invalid')).status, 400);
  assert.equal(await database.prisma.hitlResponse.count({ where: { requestId } }), 0);
  const response = await vote(decision);
  assert.equal(response.status, 200, await response.text());
  assert.equal((await vote(decision)).status, 409);
  const request = await database.prisma.hitlRequest.findUniqueOrThrow({
    where: { id: requestId }, include: { responses: true },
  });
  assert.equal(request.status, 'completed');
  assert.equal(request.respondedBy, userId);
  assert.equal(request.responses.length, 1);
  assert.equal(request.responses[0].decision, decision);
} finally {
  await new Promise<void>((done, reject) => server.close((error?: Error) => error ? reject(error) : done()));
  await database.disconnect();
}
