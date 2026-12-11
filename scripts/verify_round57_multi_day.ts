/** Verify the app's real route against an isolated PostgreSQL database and explicit consent epochs. */
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { writeFileSync } from 'node:fs';
import express from '../server/node_modules/express';
import jwt from '../server/node_modules/jsonwebtoken';
import prisma from '../server/src/config/database';
import { config } from '../server/src/config';
import router from '../server/src/routes/support-agent.routes';
import { errorHandler } from '../server/src/middlewares/errorHandler';
import { COLLECTION_TYPE, COLLECTION_PURPOSE } from '../server/src/services/longitudinal-collection.service';
import { forecastDay } from '../server/src/services/personal-forecast';
import { replayMultiDay } from '../server/src/services/multi-day-forecast';

async function main(): Promise<void> {
  assert.equal(process.env.DATABASE_URL, 'postgresql://postgres@127.0.0.1:55432/aic_round57_forecast');
  const makeUser = () => prisma.user.create({ data: {
    email: `fixture57-${randomUUID()}@example.invalid`, password: 'isolated-fixture', nickname: '模拟试用',
  } });
  const [owner, other] = await Promise.all([makeUser(), makeUser()]);
  const day = forecastDay(new Date());
  const localStart = day * 86400000 - 8 * 3600000;
  const at = (offset: number, seconds = 1) => new Date(localStart + offset * 86400000 + seconds * 1000);
  const app = express();
  app.use('/api/support-agent', router);
  app.use(errorHandler);
  const server = app.listen(0,'127.0.0.1');
  await new Promise<void>(ok => server.on('listening',ok));
  const endpoint = `http://127.0.0.1:${(server.address() as {port:number}).port}/api/support-agent/multi-day-forecast`;
  const request = async (id?: string, spoof = false) => {
    const token = id ? jwt.sign({ userId:id,role:'PATIENT' },config.jwt.secret,{expiresIn:'5m'}) : '';
    const res = await fetch(endpoint+(spoof?`?userId=${owner.id}`:''), {headers:token?{Authorization:`Bearer ${token}`}:{}});
    return { status:res.status, cache:res.headers.get('cache-control'), body:await res.json() as any };
  };
  try {
    assert.equal((await request()).status,401);
    assert.deepEqual((await request(owner.id)).body.data,{enabled:false,forecasts:[]});
    const consent = await prisma.consentRecord.create({data:{userId:owner.id,dataType:COLLECTION_TYPE,purpose:COLLECTION_PURPOSE,
      granted:true,grantedAt:at(-30),version:'1.0'}});
    const epoch = `${consent.id}:${consent.grantedAt!.getTime()}`;
    const rows = Array.from({length:24},(_,i) => ({
      id:randomUUID(),userId:owner.id,recordId:randomUUID(),consentEpoch:epoch, revision:1,
      score:5,observedAt:at(i-23),knownAt:at(i-23),
    }));
    await prisma.longitudinalCollectionJob.createMany({data:rows.slice(-14)});
    const early = (await request(owner.id)).body.data.forecasts;
    assert.equal(early[0].status,'experimental');
    assert.equal(early[1].reason,'insufficient_mature_errors');
    await prisma.longitudinalCollectionJob.createMany({data:rows.slice(0,-14)});
    const published = await request(owner.id);
    assert.equal(published.status,200);
    assert.equal(published.cache,'no-store');
    assert.ok(Number.isFinite(Date.parse(published.body.data.issuedAt)));
    assert.deepEqual(published.body.data.forecasts.map((f:any)=>[f.horizon,f.status,f.score,f.errorBand.low,f.errorBand.high]),
      [[3,'experimental',5,5,5],[7,'experimental',5,5,5]]);

    await prisma.longitudinalCollectionJob.create({data:{...rows[6],id:randomUUID(),revision:2,
      previousId:rows[6].id,score:10,knownAt:at(0)}});
    assert.deepEqual((await request(owner.id)).body.data.forecasts,published.body.data.forecasts);
    assert.deepEqual((await request(other.id,true)).body.data,{enabled:false,forecasts:[]});
    await prisma.consentRecord.update({where:{id:consent.id},data:{granted:false}});
    assert.deepEqual((await request(owner.id)).body.data,{enabled:false,forecasts:[]});
    await prisma.consentRecord.update({where:{id:consent.id},data:{granted:true,grantedAt:at(-1)}});
    assert.ok((await request(owner.id)).body.data.forecasts.every((f:any)=>f.reason==='latest_day_missing'));
    const panel = Array.from({length:45},(_,i)=>({day:day+i,score:4+i%5})).filter((_,i)=>i!==22);
    for (const h of [3,7] as const) {
      const full = replayMultiDay(panel,h);
      assert.deepEqual(full.slice(0,27),replayMultiDay(panel.slice(0,27),h));
    }
    if (process.env.ROUND57_HTTP_REPORT) writeFileSync(process.env.ROUND57_HTTP_REPORT, JSON.stringify({
      status:'passed', postgres:'real isolated PostgreSQL 16', route:'/api/support-agent/multi-day-forecast',
      cases:['auth','consent','14-day cold start per horizon','qualified 3/7-day output','no-store','late revision excluded',
        'user isolation','withdrawal','epoch reset','prefix invariance'],
    },null,2));
    console.log('Round57 clinical-free forecast pilot route: 10 checks passed');
  } finally {
    await new Promise<void>(ok => server.close(() => ok()));
    await prisma.$disconnect();
  }
}
void main().catch((error:unknown)=>{ console.error(error);process.exitCode=1; });
