import assert from 'node:assert/strict';
import { randomBytes, randomUUID } from 'node:crypto';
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
  const identity = {
    organizationId, userId, userName: 'Fixture reviewer', userEmail: 'reviewer@example.invalid',
  };
  await assert.rejects(waitpoint.createManifest(requestId, { ...identity, userId: randomUUID() }), /not found/);
  await assert.rejects(waitpoint.createManifest(requestId, { ...identity, organizationId: randomUUID() }), /not found/);
  const manifest = await waitpoint.createManifest(requestId, identity);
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
  const jwt = require('jsonwebtoken');
  const claims = waitpoint.verifyAccessToken(manifest.publicAccessToken, requestId);
  const signed = (changes: object) => jwt.sign({ ...claims, ...changes }, process.env.HITL_WAITPOINT_SECRET);
  assert.equal((await vote('approve', signed({ userId: randomUUID() }))).status, 409);
  assert.equal((await vote('approve', signed({ organizationId: randomUUID() }))).status, 404);
  assert.equal(await database.prisma.hitlResponse.count({ where: { requestId } }), 0);
  if (decision === 'cancel') {
    // Keep cancellation open until the signed approval blocks on its review row.
    let pending: Promise<Response>;
    await database.prisma.$transaction(async (tx) => {
      await tx.$executeRaw`UPDATE marie_scheduler.job SET state='cancelled'
        WHERE id=(SELECT job_id FROM marie_runtime.hitl_request WHERE id=${requestId}::uuid)`;
      pending = vote('approve');
      for (let i = 0; i < 100; i++) {
        const [row] = await tx.$queryRaw`SELECT EXISTS(SELECT FROM pg_stat_activity
          WHERE pg_backend_pid()=ANY(pg_blocking_pids(pid))) AS blocked`;
        if (row.blocked) return;
        await new Promise(resolve => setTimeout(resolve, 20));
      }
      assert.fail('Approval never waited on cancellation');
    });
    assert.equal((await pending!).status, 409);
    assert.equal(await database.prisma.hitlResponse.count({ where: { requestId } }), 0);
  } else {
    if (process.env.MARIE_TEST_REVIEW_ROLLBACK === '1') {
      // Fail the final write after the vote insert in this disposable database.
      await database.prisma.$executeRaw`ALTER TABLE marie_runtime.hitl_request
        ADD CONSTRAINT test_storage_failure CHECK (status <> 'completed') NOT VALID`;
      assert.equal((await vote(decision)).status, 500);
      assert.equal(await database.prisma.hitlResponse.count({ where: { requestId } }), 0);
      await database.prisma.$executeRaw`ALTER TABLE marie_runtime.hitl_request DROP CONSTRAINT test_storage_failure`;
    }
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
  }
} finally {
  await new Promise<void>((done, reject) => server.close((error?: Error) => error ? reject(error) : done()));
  await database.disconnect();
}
