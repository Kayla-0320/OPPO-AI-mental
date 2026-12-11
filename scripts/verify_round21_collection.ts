/** 隔离真实PostgreSQL+真实Python副本验证；禁止连接用户数据库。 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import express from '../server/node_modules/express';
import jwt from '../server/node_modules/jsonwebtoken';
import prisma from '../server/src/config/database';
import { config } from '../server/src/config';
import router from '../server/src/routes/longitudinal.routes';
import { errorHandler } from '../server/src/middlewares/errorHandler';
import { longitudinalRequest } from '../server/src/services/longitudinal-transport';
import { setCollectionConsent, createTrackedMoodRecord, updateTrackedMoodRecord, createTrackedCheckIn, updateTrackedCheckIn, LongitudinalCollectionWorker } from '../server/src/services/longitudinal-collection.service';

async function main(): Promise<void> {
  assert.ok(process.env.DATABASE_URL?.startsWith('postgresql://postgres@127.0.0.1:55432/'), 'only isolated fixture database is allowed');
  const repo = path.resolve(__dirname, '..'); const root = path.resolve(repo, '../../..');
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'aic-round21-collection-'));
  const originalPython = process.env.LONGITUDINAL_PYTHON;
  process.env.LONGITUDINAL_MEMORY_DB = path.join(directory, 'test.sqlite3');
  process.env.LONGITUDINAL_PYTHON = path.join(root, '.venv/Scripts/python.exe');
  process.env.LONGITUDINAL_BRIDGE_TOKEN = randomUUID();
  process.env.ALGORITHM_API_URL = 'http://127.0.0.1:18789'; // 故意离线，验证同机受保护桥接。
  const user = await prisma.user.create({ data: { email: `fixture21-${randomUUID()}@example.invalid`, password: 'fixture-not-login', nickname: '回归夹具' } });
  const other = await prisma.user.create({ data: { email: `fixture21-${randomUUID()}@example.invalid`, password: 'fixture-not-login', nickname: '隔离夹具' } });
  const worker = new LongitudinalCollectionWorker(); const secondWorker = new LongitudinalCollectionWorker();
  const app = express(); app.use(express.json()); app.use('/api/longitudinal', router); app.use(errorHandler);
  const server = app.listen(0, '127.0.0.1'); await new Promise<void>(resolve => server.on('listening', resolve));
  const base = `http://127.0.0.1:${(server.address() as { port: number }).port}/api/longitudinal`;
  const token = jwt.sign({ userId: user.id, role: 'PATIENT' }, config.jwt.secret, { expiresIn: '10m' });
  async function request(route: string, method = 'GET', body?: unknown, authenticated = true): Promise<{ status: number; data: any }> {
    const res = await fetch(base + route, { method, headers: { 'Content-Type': 'application/json', ...(authenticated ? { Authorization: `Bearer ${token}` } : {}) },
      ...(body === undefined ? {} : { body: JSON.stringify(body) }) }); return { status: res.status, data: await res.json() };
  }
  const checks: string[] = [];
  try {
    assert.equal((await request('/collection/status', 'GET', undefined, false)).status, 401);
    assert.equal((await request('/collection/consent', 'POST', { enabled: true, user_id: other.id })).status, 400);
    await assert.rejects(setCollectionConsent(user.id, true)); checks.push('explicit memory and collection consent required; identity spoof rejected');
    await createTrackedMoodRecord({ userId: user.id, mood: 'calm', score: 5 });
    assert.equal(await prisma.longitudinalCollectionJob.count({ where: { userId: user.id } }), 0);
    await longitudinalRequest(user.id, '/consent', 'POST', { enabled: true });
    assert.equal((await request('/collection/consent', 'POST', { enabled: true })).status, 200);
    await prisma.$executeRawUnsafe("CREATE OR REPLACE FUNCTION aic_round21_fail_job() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF NEW.score=10 THEN RAISE EXCEPTION 'fixture job rejection'; END IF; RETURN NEW; END; $$");
    await prisma.$executeRawUnsafe('CREATE TRIGGER aic_round21_fail_job BEFORE INSERT ON longitudinal_collection_jobs FOR EACH ROW EXECUTE FUNCTION aic_round21_fail_job()');
    const moodCount = await prisma.moodRecord.count({ where: { userId: user.id } });
    try { await assert.rejects(createTrackedMoodRecord({ userId: user.id, mood: 'happy', score: 10 }));
      assert.equal(await prisma.moodRecord.count({ where: { userId: user.id } }), moodCount);
    } finally { await prisma.$executeRawUnsafe('DROP TRIGGER aic_round21_fail_job ON longitudinal_collection_jobs'); await prisma.$executeRawUnsafe('DROP FUNCTION aic_round21_fail_job()'); }
    checks.push('injected job failure rolls back mood and job together');
    const a = await createTrackedMoodRecord({ userId: user.id, mood: 'sad', score: 3 });
    await updateTrackedMoodRecord(user.id, a.id, { score: 7 });
    const check = await createTrackedCheckIn({ userId: user.id, mood: 'calm', score: 5 });
    await assert.rejects(createTrackedCheckIn({ userId: user.id, mood: 'calm', score: 5 }));
    const independent = await createTrackedMoodRecord({ userId: user.id, mood: 'happy', score: 9 });
    await updateTrackedCheckIn(user.id, check.id, { score: 6 });
    assert.equal((await prisma.moodRecord.findUniqueOrThrow({ where: { id: independent.id } })).score, 9);
    assert.equal((await prisma.moodRecord.findUniqueOrThrow({ where: { id: check.moodRecordId! } })).score, 6);
    const queued = await prisma.longitudinalCollectionJob.findMany({ where: { userId: user.id }, orderBy: [{ recordId: 'asc' }, { revision: 'asc' }] });
    assert.equal(queued.length, 5); const first = queued.find(j => j.recordId === a.id && j.revision === 1)!;
    const correction = queued.find(j => j.recordId === a.id && j.revision === 2)!;
    assert.equal(correction.previousId, first.id); assert.equal(+correction.observedAt, +first.observedAt); assert.ok(+correction.knownAt >= +first.knownAt);
    checks.push('ordinary submission, atomic linked check-in, correction revision and unrelated record integrity');
    process.env.LONGITUDINAL_PYTHON = path.join(directory, 'missing-python.exe');
    await worker.tick(); assert.ok(await prisma.longitudinalCollectionJob.count({ where: { userId: user.id, attempts: { gt: 0 }, status: 'PENDING' } }));
    process.env.LONGITUDINAL_PYTHON = path.join(root, '.venv/Scripts/python.exe');
    await prisma.longitudinalCollectionJob.updateMany({ where: { userId: user.id }, data: { availableAt: new Date(0) } });
    await Promise.all([worker.tick(), secondWorker.tick()]);
    let exported = await longitudinalRequest(user.id, '/export') as any;
    assert.equal(exported.report_versions.length, 5); assert.equal(exported.reports.length, 3);
    assert.equal(await prisma.longitudinalCollectionJob.count({ where: { userId: user.id, status: 'COMPLETE' } }), 5);
    await Promise.all([worker.tick(), secondWorker.tick()]);
    assert.equal((await longitudinalRequest(user.id, '/export') as any).report_versions.length, 5);
    assert.equal((await longitudinalRequest(other.id, '/export') as any).reports.length, 0);
    checks.push('offline durable retry, two worker claims, idempotent replay, user isolation');
    // 模拟工作进程崩溃：过期租约应被新进程接管。
    const crash = await createTrackedMoodRecord({ userId: user.id, mood: 'calm', score: 4 });
    await prisma.longitudinalCollectionJob.updateMany({ where: { recordId: crash.id }, data: { status: 'RUNNING', leaseToken: 'expired-worker', leaseUntil: new Date(0) } });
    await secondWorker.tick(); assert.equal((await longitudinalRequest(user.id, '/export') as any).report_versions.length, 6);
    checks.push('expired lease recovered after restart');
    const beforeRegrant = first.consentEpoch;
    await setCollectionConsent(user.id, false);
    assert.equal(await prisma.longitudinalCollectionJob.count({ where: { userId: user.id } }), 0);
    assert.equal((await longitudinalRequest(user.id, '/export') as any).report_versions.length, 0);
    await setCollectionConsent(user.id, true);
    await assert.rejects(longitudinalRequest(user.id, '/reports', 'POST', { observation_id: first.id, record_id: first.recordId, revision: 1,
      value: first.score, observed_at: +first.observedAt / 1000, known_at: +first.knownAt / 1000, source_schema: 'project:mood:1_10', consent_epoch: beforeRegrant }));
    checks.push('withdrawal deletes pending/completed copies; regrant rejects old epoch');
    process.env.LONGITUDINAL_PYTHON = path.join(directory, 'missing-python.exe');
    const withdrawn = await setCollectionConsent(user.id, false); assert.ok(withdrawn.cleanupPending);
    await createTrackedMoodRecord({ userId: user.id, mood: 'calm', score: 5 });
    assert.equal(await prisma.longitudinalCollectionJob.count({ where: { userId: user.id } }), 0);
    process.env.LONGITUDINAL_PYTHON = path.join(root, '.venv/Scripts/python.exe'); await worker.tick();
    const consent = await prisma.consentRecord.findFirstOrThrow({ where: { userId: user.id, dataType: 'longitudinal_self_report' } });
    assert.equal(consent.granted, false); assert.equal(consent.version, '1.0');
    checks.push('unavailable cleanup remains explicit and automatically completes; collection stops immediately');
    assert.equal((await request('/collection/status')).data.data.enabled, false);
    const result = { passed: true, database: 'isolated real PostgreSQL 17', transport: 'real local FastAPI contract via Python', checks, real_participants: 0 };
    const out = path.join(root, '_国赛优化/round21/verification'); fs.mkdirSync(out, { recursive: true });
    fs.writeFileSync(path.join(out, 'collection.json'), JSON.stringify(result, null, 2)); console.log(JSON.stringify(result));
  } finally {
    await worker.stop(); await secondWorker.stop();
    await new Promise<void>(resolve => server.close(() => resolve()));
    await prisma.user.deleteMany({ where: { id: { in: [user.id, other.id] } } }); await prisma.$disconnect();
    process.env.LONGITUDINAL_PYTHON = originalPython;
    const absolute = path.resolve(directory); if (absolute.startsWith(path.resolve(os.tmpdir()) + path.sep) && path.basename(absolute).startsWith('aic-round21-')) fs.rmSync(absolute, { recursive: true, force: true });
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
