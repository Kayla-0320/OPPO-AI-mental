import { Router, Response, NextFunction } from 'express';
import { createHash, randomUUID } from 'node:crypto';
import { z } from 'zod';
import prisma from '../config/database';
import { authenticate, authorize, AuthRequest } from '../middlewares/auth';
import { AppError } from '../middlewares/errorHandler';
import { longitudinalRequest } from '../services/longitudinal-transport';
import { collectionStatus, setCollectionConsent } from '../services/longitudinal-collection.service';
export { longitudinalRequest } from '../services/longitudinal-transport';

/** 桥接始终使用已登录身份，客户端不能提交其他人的 user_id。 */

export const eventInput = z.object({
  eventId: z.string().min(1).max(160).optional(), expectedVersion: z.number().int().min(0).default(0),
  fact: z.string().trim().min(1).max(500), topic: z.string().trim().min(1).max(100),
  kind: z.enum(['event', 'preference']).default('event'), status: z.enum(['active', 'resolved', 'revoked']).default('active'),
}).strict();

const router = Router();
router.use(authenticate, authorize('PATIENT'));
router.get('/memory', async (req: AuthRequest, res: Response, next: NextFunction): Promise<void> => {
  try { res.json({ code: 0, data: await longitudinalRequest(req.userId!, '/memory') }); } catch (error) { next(error); }
});
router.post('/consent', async (req: AuthRequest, res: Response, next: NextFunction): Promise<void> => {
  try {
    const input = z.object({ enabled: z.boolean() }).strict().parse(req.body);
    if (!input.enabled) await setCollectionConsent(req.userId!, false);
    res.json({ code: 0, data: await longitudinalRequest(req.userId!, '/consent', 'POST', input) });
  } catch (error) { next(error); }
});
router.get('/collection/status', async (req: AuthRequest, res: Response, next: NextFunction): Promise<void> => {
  try { res.json({ code: 0, data: await collectionStatus(req.userId!) }); } catch (error) { next(error); }
});
router.post('/collection/consent', async (req: AuthRequest, res: Response, next: NextFunction): Promise<void> => {
  try {
    const input = z.object({ enabled: z.boolean() }).strict().parse(req.body);
    res.json({ code: 0, data: await setCollectionConsent(req.userId!, input.enabled) });
  } catch (error) { next(error); }
});
router.post('/memory', async (req: AuthRequest, res: Response, next: NextFunction): Promise<void> => {
  try {
    const input = eventInput.parse(req.body); const now = Date.now() / 1000;
    if (input.expectedVersion > 0 && !input.eventId) throw new AppError('更新记录需要事件身份', 400);
    const eventId = input.eventId || randomUUID();
    const value = { event_id: eventId, expected_version: input.expectedVersion,
      fact: input.fact, topic: input.topic, kind: input.kind, status: input.status,
      source_id: `explicit:${createHash('sha256').update(`${eventId}:v${input.expectedVersion + 1}`).digest('hex')}`, source_text: input.fact,
      source_sha256: createHash('sha256').update(input.fact).digest('hex'), known_at: now, effective_at: now };
    res.json({ code: 0, data: await longitudinalRequest(req.userId!, '/memory', 'POST', value) });
  } catch (error) { next(error); }
});
router.delete('/memory/:eventId', async (req: AuthRequest, res: Response, next: NextFunction): Promise<void> => {
  try {
    const id = z.string().min(1).max(160).parse(req.params.eventId);
    res.json({ code: 0, data: await longitudinalRequest(req.userId!, `/memory/${encodeURIComponent(id)}`, 'DELETE') });
  } catch (error) { next(error); }
});
router.post('/sync-self-reports', async (req: AuthRequest, res: Response, next: NextFunction): Promise<void> => {
  try {
    z.object({}).strict().parse(req.body);
    const now = new Date();
    const records = await prisma.moodRecord.findMany({ where: { userId: req.userId!, recordedAt: { lte: now }, createdAt: { lte: now } },
      select: { id: true, score: true, recordedAt: true, createdAt: true }, orderBy: { createdAt: 'asc' }, take: 1000 });
    let imported = 0;
    const exported = await longitudinalRequest(req.userId!, '/export') as { report_versions?: Array<{ record_id: string; observation_id: string; value: number; revision: number; consent_epoch: string }> };
    for (const row of records) {
      if (row.score < 1 || row.score > 10) continue;
      const prior = (exported.report_versions ?? []).filter(r => r.record_id === row.id || r.observation_id === row.id).sort((a, b) => b.revision - a.revision)[0];
      if (prior && (prior.value === row.score || prior.consent_epoch)) continue;
      await longitudinalRequest(req.userId!, '/reports', 'POST', { observation_id: randomUUID(), record_id: row.id,
        revision: (prior?.revision ?? 0) + 1, supersedes_id: prior?.observation_id,
        observed_at: row.recordedAt.getTime() / 1000, known_at: Date.now() / 1000,
        value: row.score, source_schema: 'project:mood:1_10' });
      imported++;
    }
    res.json({ code: 0, data: { imported, limit: 1000, available: records.length } });
  } catch (error) { next(error); }
});
router.get('/export', async (req: AuthRequest, res: Response, next: NextFunction): Promise<void> => {
  try { res.json({ code: 0, data: await longitudinalRequest(req.userId!, '/export') }); } catch (error) { next(error); }
});
router.use((error: unknown, _req: AuthRequest, _res: Response, next: NextFunction): void => {
  next(error instanceof z.ZodError ? new AppError('记录格式不正确', 400) : error);
});
export default router;
