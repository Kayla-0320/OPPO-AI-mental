import { randomUUID } from 'node:crypto';
import { Prisma, ConsentRecord } from '@prisma/client';
import prisma from '../config/database';
import { AppError } from '../middlewares/errorHandler';
import { longitudinalRequest } from './longitudinal-transport';
import { forecastMultiDay, MULTI_DAY_INPUT_DAYS, type MultiDayForecast } from './multi-day-forecast';
import { compareMultiDayForecasts, type ComparedMultiDayForecast } from './multi-day-forecast-comparison';

export const COLLECTION_TYPE = 'longitudinal_self_report';
export const COLLECTION_PURPOSE = 'personal_tracking';
const key = (userId: string) => ({ userId_dataType_purpose: { userId, dataType: COLLECTION_TYPE, purpose: COLLECTION_PURPOSE } });
const epoch = (row: ConsentRecord): string => `${row.id}:${row.grantedAt?.getTime() ?? 0}`;

/** 同一人的授权与心情写入串行化；序列化冲突使用有限重试。 */
async function transaction<T>(userId: string, work: (tx: Prisma.TransactionClient) => Promise<T>): Promise<T> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await prisma.$transaction(async tx => {
        await tx.$executeRaw`SELECT pg_advisory_xact_lock(hashtext(${userId}), 2101)`;
        return work(tx);
      }, { isolationLevel: Prisma.TransactionIsolationLevel.Serializable, timeout: 45000 });
    } catch (error) {
      if (!(error instanceof Prisma.PrismaClientKnownRequestError) || error.code !== 'P2034' || attempt >= 2) throw error;
    }
  }
}

/** 自动采集独立授权；不会将已有事件记忆授权扩大为自评采集授权。 */
export async function setCollectionConsent(userId: string, enabled: boolean): Promise<{ enabled: boolean; cleanupPending: boolean }> {
  return transaction(userId, async tx => {
    const old = await tx.consentRecord.findUnique({ where: key(userId) });
    const grantedAt = enabled && old?.granted ? old.grantedAt! : new Date(Math.max(Date.now(), (old?.grantedAt?.getTime() ?? 0) + 1));
    const id = old?.id ?? randomUUID();
    const consentEpoch = `${id}:${grantedAt.getTime()}`;
    // 同一数据库锁覆盖同步，避免较早的启用请求覆盖后来的撤回。
    let cleanupPending = false;
    try { await longitudinalRequest(userId, '/collection-consent', 'POST', { enabled, epoch: consentEpoch }); }
    catch (error) { if (enabled) throw error; cleanupPending = true; }
    await tx.consentRecord.upsert({ where: key(userId),
      create: { id, userId, dataType: COLLECTION_TYPE, purpose: COLLECTION_PURPOSE, granted: enabled, grantedAt: enabled ? grantedAt : null, revokedAt: enabled ? null : new Date(), version: cleanupPending ? 'collection_pending_revoke' : '1.0' },
      update: { granted: enabled, version: cleanupPending ? 'collection_pending_revoke' : '1.0', ...(enabled ? { grantedAt, revokedAt: null } : { revokedAt: new Date() }) } });
    if (!enabled || !old?.granted) await tx.longitudinalCollectionJob.deleteMany({ where: { userId } });
    return { enabled, cleanupPending };
  });
}

/** 打卡与对应趋势记录使用显式外键，在同一事务写入。 */
export async function createTrackedCheckIn(data: Prisma.MoodCheckInUncheckedCreateInput): Promise<Prisma.MoodCheckInGetPayload<object>> {
  return transaction(data.userId, async tx => {
    const submittedAt = data.checkInDate ? new Date(data.checkInDate) : new Date();
    const start = new Date(submittedAt); start.setHours(0, 0, 0, 0);
    const end = new Date(start); end.setDate(end.getDate() + 1);
    if (await tx.moodCheckIn.findFirst({ where: { userId: data.userId, checkInDate: { gte: start, lt: end } }, select: { id: true } })) throw new AppError('今天已经打卡过了', 400);
    const mood = await tx.moodRecord.create({ data: { userId: data.userId, mood: data.mood, score: data.score, note: data.note, tags: data.tags } });
    const checkIn = await tx.moodCheckIn.create({ data: { ...data, moodRecordId: mood.id } });
    await appendJob(tx, mood.userId, mood.id, mood.score, mood.recordedAt, mood.createdAt); return checkIn;
  });
}

/** 更正只改关联的趋势记录；旧版无关联记录时新建有出处的记录，不猜测其他记录。 */
export async function updateTrackedCheckIn(userId: string, id: string, data: Prisma.MoodCheckInUpdateInput): Promise<Prisma.MoodCheckInGetPayload<object>> {
  return transaction(userId, async tx => {
    const old = await tx.moodCheckIn.findFirst({ where: { id, userId } });
    if (!old) throw new AppError('打卡不存在', 404);
    const checkIn = await tx.moodCheckIn.update({ where: { id }, data });
    const values = { mood: checkIn.mood, score: checkIn.score, note: checkIn.note, tags: checkIn.tags };
    const mood = old.moodRecordId ? await tx.moodRecord.update({ where: { id: old.moodRecordId }, data: values })
      : await tx.moodRecord.create({ data: { userId, ...values, recordedAt: old.checkInDate } });
    if (!old.moodRecordId) await tx.moodCheckIn.update({ where: { id }, data: { moodRecordId: mood.id } });
    await appendJob(tx, userId, mood.id, mood.score, mood.recordedAt, new Date()); return { ...checkIn, moodRecordId: mood.id };
  });
}

/** 心情记录和待采集任务在一个事务内提交，保存自评无需等待算法服务。 */
export async function createTrackedMoodRecord(data: Prisma.MoodRecordUncheckedCreateInput): Promise<Prisma.MoodRecordGetPayload<object>> {
  return transaction(data.userId, async tx => {
    const row = await tx.moodRecord.create({ data });
    await appendJob(tx, row.userId, row.id, row.score, row.recordedAt, row.createdAt);
    return row;
  });
}

/** 修订保留原观测时间，以新获知时间追加版本，避免覆盖历史预测输入。 */
export async function updateTrackedMoodRecord(userId: string, id: string, data: Prisma.MoodRecordUpdateInput): Promise<Prisma.MoodRecordGetPayload<object>> {
  return transaction(userId, async tx => {
    const old = await tx.moodRecord.findFirst({ where: { id, userId } });
    if (!old) throw new AppError('心情记录不存在', 404);
    const row = await tx.moodRecord.update({ where: { id }, data });
    await appendJob(tx, userId, id, row.score, row.recordedAt, new Date());
    return row;
  });
}

async function appendJob(tx: Prisma.TransactionClient, userId: string, recordId: string, score: number, observedAt: Date, knownAt: Date): Promise<void> {
  const consent = await tx.consentRecord.findUnique({ where: key(userId) });
  if (!consent?.granted || score < 1 || score > 10) return;
  const consentEpoch = epoch(consent);
  const previous = await tx.longitudinalCollectionJob.findFirst({ where: { userId, recordId, consentEpoch }, orderBy: { revision: 'desc' } });
  await tx.longitudinalCollectionJob.create({ data: { id: randomUUID(), userId, recordId, consentEpoch,
    revision: (previous?.revision ?? 0) + 1, previousId: previous?.id, score, observedAt,
    knownAt: new Date(Math.max(knownAt.getTime(), observedAt.getTime(), (previous?.knownAt.getTime() ?? -1) + 1)),
    availableAt: new Date(Math.max(Date.now(), (previous?.knownAt.getTime() ?? -1) + 1)) } });
}

/** 只在明确开启本人的纵向采集后，读取当前授权批次的观测。 */
export async function multiDayForecastFor(userId: string, compare = false): Promise<{
  enabled: boolean; issuedAt?: string; forecasts: Array<MultiDayForecast | ComparedMultiDayForecast>;
}> {
  return transaction(userId, async tx => {
    const consent = await tx.consentRecord.findUnique({ where: key(userId) });
    if (!consent?.granted || !consent.grantedAt) return { enabled: false, forecasts: [] };
    const now = new Date();
    const lower = new Date(now.getTime() - MULTI_DAY_INPUT_DAYS * 86400000);
    const rows = await tx.longitudinalCollectionJob.findMany({
      where: { userId, consentEpoch: epoch(consent), observedAt: { gte: lower, lte: now }, knownAt: { lte: now } },
      select: { recordId: true, revision: true, score: true, observedAt: true, knownAt: true },
    });
    const forecasts = compare ? compareMultiDayForecasts(rows, now) : forecastMultiDay(rows, now);
    return { enabled: true, issuedAt: now.toISOString(), forecasts };
  });
}

/** 状态同时核对业务授权与算法副本；服务不可用时不显示已开启。 */
export async function collectionStatus(userId: string): Promise<Record<string, unknown>> {
  const consent = await prisma.consentRecord.findUnique({ where: key(userId) });
  const state = await longitudinalRequest(userId, '/collection-status') as { enabled: boolean; epoch: string | null };
  const groups = await prisma.longitudinalCollectionJob.groupBy({ by: ['status'], where: { userId }, _count: true });
  const last = await prisma.longitudinalCollectionJob.findFirst({ where: { userId, status: 'COMPLETE' }, orderBy: { completedAt: 'desc' }, select: { completedAt: true } });
  return { enabled: !!consent?.granted && state.enabled && state.epoch === epoch(consent),
    cleanupPending: consent?.version === 'collection_pending_revoke',
    pending: groups.filter(g => ['PENDING', 'RUNNING'].includes(g.status)).reduce((n, g) => n + g._count, 0),
    delivered: groups.find(g => g.status === 'COMPLETE')?._count ?? 0, lastDeliveredAt: last?.completedAt ?? null };
}

/** 数据库租约保证重启可恢复；算法观测ID保证重复投递不会重复记录。 */
export class LongitudinalCollectionWorker {
  private timer?: NodeJS.Timeout;
  private current?: Promise<void>;
  private stopping = false;
  start(): void {
    if (this.timer) return;
    this.stopping = false;
    this.timer = setInterval(() => { void this.tick(); }, 10000); this.timer.unref(); void this.tick();
  }
  async stop(): Promise<void> { this.stopping = true; if (this.timer) clearInterval(this.timer); this.timer = undefined; await this.current; }
  async tick(): Promise<void> {
    if (this.current) return this.current;
    this.current = this.drain().catch(() => { console.warn('连续自评采集暂未完成，稍后重试'); });
    try { await this.current; } finally { this.current = undefined; }
  }
  private async drain(): Promise<void> {
    const revoked = await prisma.consentRecord.findMany({ where: { dataType: COLLECTION_TYPE, purpose: COLLECTION_PURPOSE, granted: false, version: 'collection_pending_revoke' }, take: 10 });
    for (const row of revoked) {
      if (this.stopping) return;
      await transaction(row.userId, async tx => {
        const fresh = await tx.consentRecord.findUnique({ where: key(row.userId) });
        if (fresh?.granted || fresh?.version !== 'collection_pending_revoke') return;
        try {
          await longitudinalRequest(row.userId, '/collection-consent', 'POST', { enabled: false, epoch: epoch(fresh) });
          await tx.consentRecord.update({ where: { id: fresh.id }, data: { version: '1.0' } });
        } catch { /* 下次继续；撤回后的业务写入已经停止。 */ }
      });
    }
    for (let i = 0; i < 10 && !this.stopping; i++) {
      const now = new Date();
      const due = { OR: [{ status: 'PENDING', availableAt: { lte: now } }, { status: 'RUNNING', leaseUntil: { lt: now } }] };
      const job = await prisma.longitudinalCollectionJob.findFirst({ where: due, orderBy: [{ knownAt: 'asc' }, { revision: 'asc' }] });
      if (!job) return;
      const token = randomUUID();
      const claim = await prisma.longitudinalCollectionJob.updateMany({ where: { id: job.id, ...due }, data: { status: 'RUNNING', leaseToken: token, leaseUntil: new Date(Date.now() + 120000) } });
      if (!claim.count) continue;
      const owned = { id: job.id, leaseToken: token };
      try {
        const consent = await prisma.consentRecord.findUnique({ where: key(job.userId) });
        const source = await prisma.moodRecord.findFirst({ where: { id: job.recordId, userId: job.userId }, select: { id: true } });
        const owner = await prisma.user.findUnique({ where: { id: job.userId }, select: { isActive: true } });
        if (!consent?.granted || epoch(consent) !== job.consentEpoch || !source || !owner?.isActive) {
          await prisma.longitudinalCollectionJob.deleteMany({ where: owned }); continue;
        }
        await longitudinalRequest(job.userId, '/reports', 'POST', { observation_id: job.id, record_id: job.recordId,
          revision: job.revision, supersedes_id: job.previousId, consent_epoch: job.consentEpoch,
          value: job.score, observed_at: job.observedAt.getTime() / 1000, known_at: job.knownAt.getTime() / 1000,
          source_schema: 'project:mood:1_10' });
        await prisma.longitudinalCollectionJob.updateMany({ where: owned, data: { status: 'COMPLETE', completedAt: new Date(), leaseToken: null, leaseUntil: null, errorCode: null } });
      } catch (_error) {
        await prisma.longitudinalCollectionJob.updateMany({ where: owned, data: { status: 'PENDING', attempts: { increment: 1 },
          leaseToken: null, leaseUntil: null, errorCode: 'delivery_unavailable', availableAt: new Date(Date.now() + Math.min(600000, 5000 * 2 ** Math.min(job.attempts, 7))) } });
      }
    }
  }
}
