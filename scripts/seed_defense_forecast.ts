/** 只为本次浏览器演练新建的账号写入构造的历史自评。 */
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import dotenv from '../server/node_modules/dotenv';
import { PrismaClient } from '../server/node_modules/@prisma/client';
import { forecastDay } from '../server/src/services/personal-forecast';
import { COLLECTION_TYPE, COLLECTION_PURPOSE } from '../server/src/services/longitudinal-collection.service';

dotenv.config({ path: 'server/.env' });
const prisma = new PrismaClient();

async function main(): Promise<void> {
  const [userId, email] = process.argv.slice(2);
  assert.match(email ?? '', /^defense-[0-9a-f-]+@example\.test$/);
  const user = await prisma.user.findUniqueOrThrow({ where: { id: userId } });
  assert.equal(user.email, email);
  assert.equal(user.nickname, '答辩演练');
  assert.ok(Date.now() - user.createdAt.getTime() < 15 * 60_000);
  const consent = await prisma.consentRecord.findFirstOrThrow({ where: {
    userId, dataType: COLLECTION_TYPE, purpose: COLLECTION_PURPOSE, granted: true,
  } });
  assert.ok(consent.grantedAt);
  const consentEpoch = `${consent.id}:${consent.grantedAt.getTime()}`;
  const dayMs = 86_400_000;
  const today = forecastDay(new Date()) * dayMs;
  await prisma.$transaction(async tx => {
    assert.ok(await tx.longitudinalCollectionJob.count({ where: { userId } }) <= 1);
    await tx.longitudinalCollectionJob.createMany({ data: Array.from({ length: 30 }, (_, index) => {
      const time = new Date(today - (30 - index) * dayMs + 4 * 3_600_000);
      return {
        id: randomUUID(), userId, recordId: randomUUID(), consentEpoch,
        revision: 1, score: index % 7 === 2 || index >= 28 ? 7 : 5,
        observedAt: time, knownAt: time, status: 'COMPLETE',
      };
    }) });
  });
}

void main().finally(() => prisma.$disconnect()).catch((error: unknown) => {
  console.error(error instanceof Error ? error.message.split('\n').at(-1) : '演练数据写入失败');
  process.exitCode = 1;
});
