import { randomUUID } from 'node:crypto';
import { chmod, chown, rename, rm, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const api = `http://marie-hyperdx:${process.env.HYPERDX_APP_PORT || 8080}/api`;

function request(path, options = {}) {
  return fetch(api + path, { redirect: 'manual', signal: AbortSignal.timeout(30000), ...options });
}

function post(path, data) {
  return request(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
}

async function registerFirstTeam(email, password) {
  const installation = await request('/installation');
  if (!installation.ok) throw new Error(`Installation check returned HTTP ${installation.status}`);
  const { isTeamExisting } = await installation.json();
  if (isTeamExisting === true) {
    console.log('HyperDX already has a team.');
    return;
  }
  if (isTeamExisting !== false) throw new Error('Unrecognized HyperDX installation response');

  const response = await post('/register/password', { email, password, confirmPassword: password });
  if (response.status === 409 && (await response.json()).error === 'teamAlreadyExists') return;
  if (!response.ok || (await response.json()).status !== 'success') {
    throw new Error(`First-team registration failed (HTTP ${response.status}). Check the deployment email and password.`);
  }
  console.log('Registered the first HyperDX team.');
}

async function getPersonalKey(email, password) {
  const login = await post('/login/password', { email, password });
  const cookie = login.headers.getSetCookie().map(value => value.split(';', 1)[0]).join('; ');
  if (!cookie || login.status >= 400 || login.headers.get('location')?.includes('err=')) {
    throw new Error('HyperDX sign-in failed. Check the deployment credentials for the existing team.');
  }
  const me = await request('/me', { headers: { cookie } });
  if (!me.ok) throw new Error(`HyperDX account lookup failed (HTTP ${me.status}). Check the deployment credentials.`);
  const { accessKey } = await me.json();
  if (typeof accessKey !== 'string' || !/^[A-Za-z0-9_-]+$/.test(accessKey)) {
    throw new Error('HyperDX did not return a usable personal access key.');
  }
  const headers = { Authorization: `Bearer ${accessKey}` };
  for (const path of ['/api/v2/alerts', '/api/v2/sources']) {
    const response = await request(path, { headers });
    if (!response.ok) throw new Error(`Personal key verification failed for ${path} (HTTP ${response.status}).`);
  }
  return accessKey;
}

async function bootstrap() {
  const email = process.env.HYPERDX_ADMIN_EMAIL?.trim();
  const password = process.env.HYPERDX_ADMIN_PASSWORD;
  if (!email && !password) {
    console.log('Open the HyperDX UI to register the first team or sign in to an existing account.');
    return;
  }
  if (!email || !password) throw new Error('Set both HYPERDX_ADMIN_EMAIL and HYPERDX_ADMIN_PASSWORD.');

  const endpoint = new URL(process.env.HYPERDX_API_URL || `http://127.0.0.1:${process.env.HYPERDX_UI_PORT || 8080}/api`);
  if (!['http:', 'https:'].includes(endpoint.protocol) || endpoint.username || endpoint.password || endpoint.search || endpoint.hash) {
    throw new Error('Set HYPERDX_API_URL to the published HyperDX API base URL.');
  }
  // Compose creates a missing bind directory as root. A pre-created directory
  // inherits its host owner's UID, including on workstations with a nondefault UID.
  const dir = '/var/lib/marie-hyperdx';
  const owner = (await stat(dir)).uid;
  const uid = process.env.HYPERDX_STUDIO_UID || String(owner || 1000);
  if (!/^\d+$/.test(uid) || Number(uid) >= 4294967295) throw new Error('HYPERDX_STUDIO_UID must be a numeric user ID.');
  await chmod(dir, 0o700);
  await chown(dir, Number(uid), -1);
  process.setgroups([]);
  process.setgid('node');
  process.setuid(Number(uid));
  await registerFirstTeam(email, password);
  const apiKey = await getPersonalKey(email, password);
  const temp = join(dir, `.studio-${randomUUID()}`);
  try {
    const contents = `HYPERDX_API_URL='${endpoint.href.replaceAll("'", '%27')}'\nHYPERDX_API_KEY=${apiKey}\n`;
    await writeFile(temp, contents, { flag: 'wx', mode: 0o600 });
    await rename(temp, join(dir, '.env'));
  } finally {
    await rm(temp, { force: true });
  }
  console.log('Published verified HyperDX credentials for the Studio API.');
}

bootstrap().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
