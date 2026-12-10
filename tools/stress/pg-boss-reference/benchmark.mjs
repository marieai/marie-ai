import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { setTimeout as sleep } from 'node:timers/promises';
import { PgBoss } from 'pg-boss';
import pg from 'pg';

const port = Number(process.env.MARIE_SCHEDULER_SQL_TEST_POSTGRES_PORT);
assert(Number.isInteger(port) && port > 1024 && port < 65536 && port !== 5432,
  'Run through with_scheduler_test_services.sh on disposable ports');
const size = Number(process.argv[2] ?? 50000);
const batchSize = Number(process.argv[3] ?? 50);
assert([size, batchSize].every(n => Number.isSafeInteger(n) && n > 0));
const config = {host: '127.0.0.1', port, user: 'postgres', database: 'postgres'};
const boss = new PgBoss({...config, max: 20});
const audit = new pg.Client(config);
const {version} = JSON.parse(readFileSync(new URL('../package.json',
  'file://' + createRequire(import.meta.url).resolve('pg-boss')), 'utf8'));
const queue = 'reference';
const callbacks = new Set();
let invocations = 0;
let workerError;
boss.on('error', e => { workerError = e; });
const seconds = start => (performance.now() - start) / 1000;
try {
  await audit.connect();
  const {rows: [settings]} = await audit.query(
    "SELECT current_setting('server_version') AS postgres, current_setting('fsync') AS fsync, current_setting('synchronous_commit') AS synchronous_commit");
  assert.equal(settings.fsync, 'on');
  assert.equal(settings.synchronous_commit, 'on');
  await boss.start();
  await boss.createQueue(queue);
  const start = performance.now();
  for (let i = 0; i < size; i += 500) {
    await boss.insert(queue, Array.from({length: Math.min(size - i, 500)},
      (_, n) => ({data: {sequence: i + n}})));
  }
  const preloadSeconds = seconds(start);
  const drainStart = performance.now();
  await boss.work(queue, {localConcurrency: 10, batchSize, burstWhenBatchFull: true},
    async jobs => {
      invocations++;
      for (const job of jobs) {
        assert(!callbacks.has(job.id));
        callbacks.add(job.id);
      }
    });
  let committed = 0;
  while (committed !== size) {
    if (workerError) throw workerError;
    assert(seconds(drainStart) < 180, 'Drain deadline exceeded');
    if (callbacks.size === size) {
      const {rows: [r]} = await audit.query(
        "SELECT count(*)::int AS done FROM pgboss.job WHERE name=$1 AND state='completed'", [queue]);
      committed = r.done;
    }
    if (committed !== size) await sleep(2);
  }
  const drainSeconds = seconds(drainStart);
  const {rows: [receipt]} = await audit.query(
    "SELECT count(*)::int AS total, count(DISTINCT id)::int AS distinct_ids, sum(retry_count)::int AS retries FROM pgboss.job WHERE name=$1", [queue]);
  assert.deepEqual(receipt, {total: size, distinct_ids: size, retries: 0});
  console.log(JSON.stringify({pg_boss: version, node: process.version, ...settings, jobs: size,
    local_concurrency: 10, batch_size: batchSize, insert_batch: 500, callback_batches: invocations,
    unique_callbacks: callbacks.size, durable_completions: committed, ...receipt,
    preload_seconds: preloadSeconds, drain_seconds: drainSeconds, drain_jobs_per_second: size / drainSeconds,
    combined_jobs_per_second: size / (preloadSeconds + drainSeconds)}));
} finally {
  await boss.stop();
  await audit.end();
}
