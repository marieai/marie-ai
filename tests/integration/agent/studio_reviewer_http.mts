import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [checkout, reviewer, organizationId] = process.argv.slice(2);
assert.ok(checkout && reviewer && organizationId);
const load = (path: string) => import(pathToFileURL(resolve(checkout, path)).href);
const require = createRequire(resolve(checkout, 'packages/api/package.json'));
const express = require('express');
const { createExpressMiddleware } = require('@trpc/server/adapters/express');

process.env.JWT_ACCESS_SECRET = randomBytes(32).toString('hex');
process.env.JWT_REFRESH_SECRET = randomBytes(32).toString('hex');
process.env.HITL_WAITPOINT_SECRET = randomBytes(32).toString('hex');
const { Container } = await load('packages/@marie/di/dist/index.js');
const { DatabaseService, HitlRequestRepository } = await load('packages/@marie/db/dist/index.js');
const { JwtService } = await load('packages/api/src/services/jwt.service.ts');
const { HitlCompletionService } = await load('packages/api/src/server/services/hitl-completion.service.ts');
const { HitlWaitpointService } = await load('packages/api/src/server/services/hitl-waitpoint.service.ts');
const { createHitlWaitpointRoutes } = await load('packages/api/src/server/http/hitl-waitpoints.ts');
const { router } = await load('packages/api/src/server/trpc/index.ts');
const { hitlRouter } = await load('packages/api/src/server/trpc/routers/hitl.router.ts');

const database = new DatabaseService();
const prisma = database.prisma;
const repository = new HitlRequestRepository(database);
Container.set(HitlRequestRepository, repository);
Container.set(HitlCompletionService, new HitlCompletionService(repository));
Container.set(HitlWaitpointService, new HitlWaitpointService(repository));

const jwt = new JwtService();
const account = await prisma.user.findUniqueOrThrow({ where: { id: reviewer } });
const { accessToken } = jwt.generateTokenPair({ userId: reviewer, email: account.email, roleSlug: account.roleSlug });
const app = express();
app.use('/api/hitl', createHitlWaitpointRoutes());
app.use('/api/trpc', createExpressMiddleware({
  router: router({ hitl: hitlRouter }),
  // The fixture issues the browser session. Both routers and their authorization checks use the runtime database.
  async createContext({ req }: { req: { headers: { authorization?: string } } }) {
    const bearer = jwt.extractBearerToken(req.headers.authorization);
    const payload = bearer && jwt.verifyAccessToken(bearer);
    const user = payload ? await prisma.user.findFirst({ where: { id: payload.userId, isActive: true } }) : null;
    const membership = user && await prisma.organizationMembership.findFirst({
      where: { userId: user.id, organizationId, status: 'active' }, include: { organization: true },
    });
    return {
      prisma,
      user,
      isAdmin: false,
      activeOrganization: membership?.organization,
      activeOrganizationMembership: membership,
    };
  },
}));
const server = app.listen(0, '127.0.0.1');
try {
  await once(server, 'listening');
  const origin = `http://127.0.0.1:${server.address().port}`;
  process.stdout.write(JSON.stringify({ origin, accessToken }) + '\n');
  process.stdin.resume();
  await once(process.stdin, 'end');
} finally {
  await new Promise<void>((done) => server.close(() => done()));
  await database.disconnect();
}
