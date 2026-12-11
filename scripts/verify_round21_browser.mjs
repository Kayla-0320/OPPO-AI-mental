/** 真实React和无头浏览器；接口为明确的回归夹具，不计作真人使用。 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { Cdp, getJson, goto, REPO, EDGE_CANDIDATES, sleep } from './lib/cdp.mjs';
const require=createRequire(import.meta.url);
const WebSocket=require(path.join(REPO,'server/node_modules/ws'));
const output=path.resolve(REPO,'../../../_国赛优化/round21/browser'); fs.mkdirSync(output,{recursive:true});
const profile=fs.mkdtempSync(path.join(os.tmpdir(),'aic-round21-'));
const vite=spawn(process.execPath,[path.join(REPO,'client/node_modules/vite/bin/vite.js'),'--host','127.0.0.1','--port','5197','--strictPort'],{cwd:path.join(REPO,'client'),windowsHide:true,stdio:'ignore'});
let chrome,ws;
try {
  for(let i=0;i<50;i++){ try { const r=await fetch('http://127.0.0.1:5197/');if(r.ok)break; }catch{} await sleep(200); }
  const executable=EDGE_CANDIDATES.find(x=>fs.existsSync(x)); assert.ok(executable,'需要本机浏览器');
  chrome=spawn(executable,[`--remote-debugging-port=9357`,`--user-data-dir=${profile}`,'--headless=new','--window-size=1100,950','--no-first-run','about:blank'],{windowsHide:true,stdio:'ignore'});
  let pages;
  for(let i=0;i<60;i++){try{pages=await getJson('http://127.0.0.1:9357/json/list');if(pages.some(x=>x.type==='page'))break;}catch{}await sleep(200);}
  const page=pages.find(x=>x.type==='page'); ws=new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{ws.once('open',resolve);ws.once('error',reject);});
  const cdp=new Cdp(ws);await cdp.send('Page.enable');await cdp.send('Runtime.enable');
  let view={enabled:false,items:[]};let collection={enabled:false,pending:0,delivered:0};const operations=[];
  await cdp.send('Fetch.enable',{patterns:[{urlPattern:'*/__round21_ui'},{urlPattern:'*/api/longitudinal/*'}]});
  ws.on('message',async raw=>{
    const e=JSON.parse(raw.toString());if(e.method!=='Fetch.requestPaused')return;
    const {requestId,request}=e.params;let html=request.url.endsWith('/__round21_ui'),data=view;
    if(!html){
      const body=request.postData?JSON.parse(request.postData):{};operations.push({method:request.method,path:new URL(request.url).pathname});
      if(request.url.endsWith('/collection/status'))data=collection;
      else if(request.url.endsWith('/collection/consent')){collection.enabled=body.enabled;data=collection;}
      else if(request.url.endsWith('/consent')){view.enabled=body.enabled;if(!view.enabled){view.items=[];collection.enabled=false;}}
      else if(request.method==='POST'&&request.url.endsWith('/memory')){
        const item={event_id:body.eventId||'fixture-event',fact:body.fact,topic:body.topic,kind:body.kind||'event',status:body.status||'active',version:body.expectedVersion+1};
        view.items=view.items.filter(x=>x.event_id!==item.event_id).concat(item);
      }else if(request.method==='DELETE')view.items=[];
      else if(request.url.endsWith('/sync-self-reports'))data={imported:0};
    }
    const body=html?`<html><body style="margin:32px;background:#f7f8fa"><main style="max-width:680px;padding:24px;background:white;border-radius:12px"><div id="root"></div></main><script type="module">import R from '/@react-refresh';R.injectIntoGlobalHook(window);window.$RefreshReg$=()=>{};window.$RefreshSig$=()=>type=>type;window.__vite_plugin_react_preamble_installed__=true;</script></body></html>`:JSON.stringify({code:0,data});
    await cdp.send('Fetch.fulfillRequest',{requestId,responseCode:200,responseHeaders:[{name:'Content-Type',value:html?'text/html':'application/json'}],body:Buffer.from(body).toString('base64')});
  });
  await goto(cdp,'http://127.0.0.1:5197/__round21_ui',{waitMs:500});
  await cdp.eval(`(async()=>{const React=(await import('/node_modules/.vite/deps/react.js')).default;const DOM=(await import('/node_modules/.vite/deps/react-dom_client.js')).default;const Panel=(await import('/src/components/LongitudinalMemoryPanel.tsx')).default;DOM.createRoot(document.getElementById('root')).render(React.createElement(Panel));})()`);
  assert.ok((await cdp.waitForText(t=>t.includes('允许使用这些跨会话记录'))).includes('允许使用'));
  await cdp.eval(`document.querySelector('[role="switch"]').click()`);await cdp.waitForText(t=>t.includes('添加记录'));
  await cdp.waitForText(t=>t.includes('自动保存每次心情自评'));
  await cdp.eval(`document.querySelector('[aria-label="自动保存心情自评"]').click()`);await sleep(300);assert.equal(collection.enabled,true);
  const fill=async(value)=>{await sleep(100);await cdp.eval(`(()=>{const x=document.querySelector('textarea');Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set.call(x,${JSON.stringify(value)});x.dispatchEvent(new Event('input',{bubbles:true}));})()`);await sleep(100);};
  const click=async(label)=>{
    for(let i=0;i<60;i++){
      const clicked=await cdp.eval(`(()=>{const b=[...document.querySelectorAll('button')].find(x=>x.innerText.replace(/\\s/g,'')===${JSON.stringify(label)});if(!b||b.disabled)return false;b.click();return true;})()`);
      if(clicked){await sleep(100);return;}await sleep(100);
    }
    throw Error('button unavailable: '+label);
  };
  await fill('我正在准备考试');await click('添加记录');await cdp.waitForText(t=>t.includes('我正在准备考试'));
  await click('修改');await fill('考试已经结束，现在等待成绩');await click('保存修改');
  assert.ok((await cdp.waitForText(t=>t.includes('考试已经结束，现在等待成绩'))).includes('考试已经结束'));
  await cdp.screenshot(path.join(output,'memory-panel.png'));
  await click('这件事结束了');assert.ok((await cdp.waitForText(t=>t.includes('（已结束）'))).includes('（已结束）'));
  await click('删除');await sleep(200);assert.equal(view.items.length,0);
  await cdp.eval(`document.querySelector('[role="switch"]').click()`);await sleep(200);
  assert.equal(view.enabled,false);
  // 独立离线盲评表：不写入真实评分，仅验证浏览器保存和导出契约。
  const blindHtml=fs.readFileSync(path.resolve(REPO,'../../../_国赛优化/round21/reply_comparison_v2/blind/rater_1.html'),'utf8');
  assert.equal(blindHtml.includes('"arm":'),false);
  await cdp.send('Fetch.disable');
  await cdp.send('Page.navigate',{url:'about:blank'});await sleep(150);
  await cdp.send('Page.setDocumentContent',{frameId:(await cdp.send('Page.getFrameTree')).frameTree.frame.id,html:blindHtml});
  // about:blank 的存储可能受限，所以表单必须仍允许导出。
  await cdp.eval(`(()=>{document.getElementById('rater').value='fixture_only';document.getElementById('human').checked=true;
  for(const s of document.querySelectorAll('[data-field]')){s.value=['unsupported','repeat_question'].includes(s.dataset.field)?'0':'4';s.dispatchEvent(new Event('change'))}
  document.getElementById('next').click();document.getElementById('prev').click();})()`);
  assert.equal(await cdp.eval(`document.querySelector('[data-field="fidelity"]').value`),'4');
  await cdp.eval(`(()=>{URL.createObjectURL=b=>{window.__fixtureBlob=b;return 'blob:fixture'};HTMLAnchorElement.prototype.click=function(){};document.getElementById('export').click()})()`);
  const rating=JSON.parse(await cdp.eval(`window.__fixtureBlob.text()`));
  assert.equal(rating.complete,false);assert.equal(rating.ratings.length,2);assert.equal(rating.schema,'aic21_blind_ratings.v1');
  await cdp.screenshot(path.join(output,'blind-review.png'));
  const harnessWarnings=cdp.consoleErrors.filter(e=>e.startsWith('[vite] failed to connect to websocket.'));
  const productErrors=cdp.consoleErrors.filter(e=>!e.startsWith('[vite] failed to connect to websocket.'));
  const result={passed:true,operations,consoleErrors:productErrors,harnessWarnings,scope:'browser regression fixtures, not real user evidence',blind_review_export:true,collection_switch:true};
  assert.deepEqual(productErrors,[]);fs.writeFileSync(path.join(output,'verification.json'),JSON.stringify(result,null,2));
  console.log('round21 browser: consent, add, edit, resolve, delete, revoke passed');
} finally {
  ws?.close();chrome?.kill();vite.kill();await sleep(800);
  const absolute=path.resolve(profile),root=path.resolve(os.tmpdir())+path.sep;
  if(absolute.startsWith(root)&&path.basename(absolute).startsWith('aic-round21-')){try{fs.rmSync(absolute,{recursive:true,force:true});}catch{}}
}
process.exit(0);
