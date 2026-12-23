// Run with test-system-webhook.sh inside the pinned image. No external deliveries.
const assert = require('node:assert/strict');
const { createHmac } = require('node:crypto');
const { renderAlertTemplate } = require('/app/packages/api/build/tasks/checkAlerts/template.js');
const url = 'http://marie-studio:3500/api/alert-callbacks';
const token = 'a'.repeat(64);
const system = {
  _id: 'system', service: 'generic', url,
  name: 'M3 Forge system ' + createHmac('sha256', token).update(url).digest('hex').slice(0, 24),
  headers: new Map([['x-marie-alert-token', token]]),
};
const direct = { _id: 'direct', service: 'slack', name: 'Team', url: 'https://example.test/chat' };
const scoped = { _id: 'scoped', service:'generic', name: 'M3 Forge scoped', url: url + '/v1/connection/registration' };
const channel = webhookId => ({ type: 'webhook', webhookId });

async function deliver(targets, webhooks, state = 'ALERT') {
  const jobs = [];
  const alert = {
    id: 'external-rule', source: 'inline', name: 'External', interval: '1m',
    threshold: 10, thresholdType: 'above', ...targets,
  };
  const args = {
    alertProvider: { buildAlertDetailsLink: () => 'https://example.test/details' },
    teamId: 'team', teamWebhooksById: new Map(webhooks.map(w => [w._id, w])),
    dispatcher: { dispatch: async job => { jobs.push(job); } },
    title: 'External', template: '', state,
    view: { alert, startTime: new Date(0), endTime: new Date(60000), value: 42, granularity: '1 minute' },
  };
  const before = JSON.stringify(alert);
  const result = await renderAlertTemplate(args);
  assert.deepEqual(result.failures, []);
  assert.equal(JSON.stringify(alert), before);
  assert.ok(jobs.every(job => job.alertId === alert.id && job.message.state === state));
  return jobs.map(job => job.populatedChannel.channel._id);
}

async function run() {
  const old = { ...system, name: 'M3 Forge', _id: 'old' };
  assert.deepEqual(await deliver({channels:[channel('direct'),channel('old')]}, [direct,old,system]), ['direct','system']);
  const legacy = { channel: channel('direct') };
  assert.deepEqual(await deliver(legacy, [direct,system]), ['direct','system']);
  assert.deepEqual(await deliver({channels:[channel('direct'), channel('system')]}, [direct,system], 'OK'), ['direct','system']);
  assert.deepEqual(await deliver({channels:[channel('scoped')]}, [system,scoped]), ['scoped','system']);
  assert.deepEqual(await deliver({}, [system]), ['system']);
  assert.deepEqual(await deliver(legacy, [direct]), ['direct']);
  assert.deepEqual(await deliver(legacy, [direct,{...system,url:'https://other.test/'}]), ['direct']);
  assert.deepEqual(await deliver(legacy, [direct,{...system,headers:new Map()}]), ['direct']);
  assert.deepEqual(await deliver(legacy, [direct,{...system,queryParams:new Map([['extra','1']])}]), ['direct']);
  console.log('PASS HyperDX dispatch preserves original targets and adds one trusted system webhook per notification.');
}
run().then(() => process.exit(0)).catch(error => { console.error(error); process.exit(1); });
