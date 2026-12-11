/** 真HTTP桥接与JWT中间件；数据库身份使用有界夹具，不读写真实账号。 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import express from '../server/node_modules/express';
import jwt from '../server/node_modules/jsonwebtoken';
import prisma from '../server/src/config/database';
import { config } from '../server/src/config';
import { errorHandler } from '../server/src/middlewares/errorHandler';
import router from '../server/src/routes/longitudinal.routes';
import { longitudinalPrivacy } from '../server/src/services/longitudinal-privacy';
import privacyService from '../server/src/services/privacy.service';

async function main(): Promise<void> {
  const repo=path.resolve(__dirname,'..'); const root=path.resolve(repo,'../../..');
  const directory=fs.mkdtempSync(path.join(os.tmpdir(),'aic-round20-http-'));
  const beforeToken=process.env.LONGITUDINAL_BRIDGE_TOKEN, beforeBase=process.env.ALGORITHM_API_URL;
  const beforeDb=process.env.LONGITUDINAL_MEMORY_DB;
  process.env.LONGITUDINAL_MEMORY_DB=path.join(directory,'test.sqlite3');
  process.env.LONGITUDINAL_BRIDGE_TOKEN=randomUUID(); process.env.ALGORITHM_API_URL='http://127.0.0.1:18782';
  const find=prisma.user.findUnique;
  (prisma.user.findUnique as unknown) = async (input: { where: { id: string } }) => {
    const id=input.where.id; return ['fixture-alice','fixture-bob','fixture-doctor'].includes(id)
      ? { id, role: id.endsWith('doctor') ? 'DOCTOR' : 'PATIENT', isActive: true } : null;
  };
  const code="from fastapi import FastAPI; from api.longitudinal import router; import uvicorn; app=FastAPI(); app.include_router(router,prefix='/api/v1'); uvicorn.run(app,host='127.0.0.1',port=18782,log_level='error')";
  const python=spawn(path.join(root,'.venv/Scripts/python.exe'),['-c',code],{cwd:path.join(repo,'algorithm'),windowsHide:true,
    env:{...process.env,LONGITUDINAL_MEMORY_DB:path.join(directory,'test.sqlite3')},stdio:['ignore','pipe','pipe']});
  let logs='';python.stderr?.on('data',x=>{logs+=x.toString();});
  const app=express();app.use(express.json());app.use('/api/longitudinal',router);app.use(errorHandler);
  const server=app.listen(0,'127.0.0.1');await new Promise<void>(resolve=>server.on('listening',resolve));
  const address=server.address() as {port:number};const base=`http://127.0.0.1:${address.port}/api/longitudinal`;
  const token=(id: string) => jwt.sign({userId:id,role:'PATIENT'},config.jwt.secret,{expiresIn:'3m'});
  async function request(id: string|null, route: string, method='GET', body?: unknown): Promise<{status:number;body:any}> {
    const response=await fetch(base+route,{method,headers:{...(id?{Authorization:`Bearer ${token(id)}`}:{ }), 'Content-Type':'application/json'},...(body===undefined?{}:{body:JSON.stringify(body)})});
    return {status:response.status,body:await response.json()};
  }
  try {
    let ready=false;
    for(let i=0;i<80;i++){
      try{const r=await fetch('http://127.0.0.1:18782/openapi.json');if(r.ok){ready=true;break;}}catch{}
      await new Promise(r=>setTimeout(r,100));
    }
    assert.ok(ready,logs.slice(-800));
    assert.equal((await request(null,'/memory')).status,401);
    assert.equal((await request('fixture-doctor','/memory')).status,403);
    assert.equal((await request('deleted-user','/memory')).status,401);
    assert.equal((await request('fixture-alice','/consent','POST',{enabled:true,user_id:'fixture-bob'})).status,400);
    assert.equal((await request('fixture-alice','/consent','POST',{enabled:true})).status,200);
    const added=await request('fixture-alice','/memory','POST',{fact:'我正在准备考试',topic:'学业'});
    assert.equal(added.status,200);const event=added.body.data;
    assert.equal((await request('fixture-bob','/memory')).body.data.items.length,0);
    assert.equal((await request('fixture-alice','/memory')).body.data.items.length,1);
    const exported=await longitudinalPrivacy('fixture-alice','export') as {memory_versions:unknown[]};
    assert.equal(exported.memory_versions.length,1);
    const changed=await request('fixture-alice','/memory','POST',{eventId:event.event_id,expectedVersion:1,fact:'考试已经结束',topic:'学业',status:'resolved'});
    assert.equal(changed.status,200);assert.equal(changed.body.data.version,2);
    assert.equal((await request('fixture-alice','/memory','POST',{eventId:event.event_id,expectedVersion:1,fact:'旧版本不能覆盖',topic:'学业'})).status,409);
    await request('fixture-bob',`/memory/${event.event_id}`,'DELETE');
    assert.equal((await request('fixture-alice','/memory')).body.data.items.length,1);
    await request('fixture-alice',`/memory/${event.event_id}`,'DELETE');
    assert.equal((await request('fixture-alice','/memory')).body.data.items.length,0);
    await request('fixture-alice','/consent','POST',{enabled:false});
    assert.equal((await request('fixture-alice','/memory')).body.data.enabled,false);
    await longitudinalPrivacy('fixture-alice','clear');
    const originalSummary=privacyService.dataSummary, originalDelete=prisma.user.delete, originalPython=process.env.LONGITUDINAL_PYTHON;
    let deletedWithoutCleanup=false;
    try {
      (privacyService.dataSummary as unknown)=async()=>({items:[]});
      (prisma.user.delete as unknown)=async()=>{deletedWithoutCleanup=true;return {};};
      process.env.LONGITUDINAL_PYTHON=path.join(directory,'missing-python.exe');
      await assert.rejects(privacyService.erase('fixture-alice','account'));
      assert.equal(deletedWithoutCleanup,false);
    } finally {
      (privacyService.dataSummary as unknown)=originalSummary;(prisma.user.delete as unknown)=originalDelete;
      if(originalPython===undefined)delete process.env.LONGITUDINAL_PYTHON;else process.env.LONGITUDINAL_PYTHON=originalPython;
    }
    const output={passed:true,scope:'real Express JWT + HTTP + FastAPI + temporary SQLite; database user lookup is fixture; privacy CLI and failed-cleanup guard tested'};
    fs.writeFileSync(path.join(root,'_国赛优化/round20/http_verification.json'),JSON.stringify(output,null,2));
    console.log('round20 HTTP: JWT, role, owner isolation, strict payload, revision conflict and revoke passed');
  } finally {
    server.close();python.kill();(prisma.user.findUnique as unknown)=find;
    if(beforeToken===undefined)delete process.env.LONGITUDINAL_BRIDGE_TOKEN;else process.env.LONGITUDINAL_BRIDGE_TOKEN=beforeToken;
    if(beforeBase===undefined)delete process.env.ALGORITHM_API_URL;else process.env.ALGORITHM_API_URL=beforeBase;
    if(beforeDb===undefined)delete process.env.LONGITUDINAL_MEMORY_DB;else process.env.LONGITUDINAL_MEMORY_DB=beforeDb;
    await prisma.$disconnect();await new Promise(r=>setTimeout(r,500));
    const absolute=path.resolve(directory), temp=path.resolve(os.tmpdir())+path.sep;
    if(absolute.startsWith(temp)&&path.basename(absolute).startsWith('aic-round20-http-')){try{fs.rmSync(absolute,{recursive:true,force:true});}catch{}}
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
