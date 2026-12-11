/** 用真实 React 页面和可控迟到响应验证会话隔离。所有 API 均为夹具。 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { goto, injectAuth, launchBrowser, REPO, sleep } from './lib/cdp.mjs';

const url = process.env.ROUND55_CHAT_URL || 'http://127.0.0.1:5195';
const buildProbe = process.env.ROUND55_BUILD_PROBE;
assert.ok(!buildProbe || ['baseline', 'optimized'].includes(buildProbe));
const browser = await launchBrowser({ port: 9555, width: 1366, height: 768 });
const output = path.resolve(REPO, '../../..', '_国赛优化', 'round55');
const users = { id: 'scope-qa', role: 'PATIENT', username: 'rehearsal', realName: '离线核验' };
const now = '2026-11-26T12:00:00+08:00';
const message = (id, content, role = 'assistant') => ({ id, content, role, createdAt: now });
const sourceQuote = '我想先自己理一理。';
const conversations = [{ id: 'scope-a', title: '演练会话甲' }, { id: 'scope-b', title: '演练会话乙' }];
const held = {};
let holdHistory = false;
let resumedHistory = false;
let supportHealthy = false;
const failures = [];
const supportOverview = {
  state: { schema: 'support-agent.v1', revision: 1, enabled: false, preferredTool: 'none', actions: [],
    background: { enabled: false, notifyInApp: false, intervalHours: 24, quietStart: 22, quietEnd: 8, nextRunAt: null, events: [] } },
  trend: { observations: 0, latestScore: null, mean: null, change: null, stale: true, label: '暂无自评', points: [] },
  suggestionEligible: false, context: { status: 'unavailable', goal: 'unspecified', evidence: [], revoked: 0 }, modelReference: null,
};

try {
  const { cdp } = browser;
  await injectAuth(cdp, { accessToken: 'scope-probe', refreshToken: 'scope-probe', user: users });
  await cdp.send('Fetch.enable', { patterns: [{ urlPattern: '*/api/*' }] });
  const fulfill = (requestId, data, status = 200, type = 'application/json') => cdp.send('Fetch.fulfillRequest', {
    requestId, responseCode: status, responseHeaders: [
      { name: 'Content-Type', value: type }, { name: 'Access-Control-Allow-Origin', value: '*' },
      { name: 'Access-Control-Allow-Headers', value: '*' }, { name: 'Access-Control-Allow-Methods', value: 'GET,POST,OPTIONS' },
    ],
    body: Buffer.from(type === 'application/json' ? JSON.stringify({ code: 0, data }) : data).toString('base64'),
  });
  const observe = async raw => {
    const event = JSON.parse(raw.toString());
    if (event.method !== 'Fetch.requestPaused') return;
    const { requestId, request } = event.params;
    const endpoint = new URL(request.url).pathname;
    try {
      if (request.method === 'OPTIONS') return await fulfill(requestId, {});
      if (endpoint.endsWith('/perception/analyze')) return await fulfill(requestId,
        JSON.stringify({ text_emotion_probs: [.2, .2, .2, .2, .2], confidence: .5 }), 200, 'text/plain');
      if (endpoint.endsWith('/conversations')) return await fulfill(requestId, { conversations, total: 2 });
      if (endpoint.endsWith('/support-agent')) return await fulfill(requestId, supportHealthy ? supportOverview : {});
      if (endpoint.endsWith('/scope-a/messages/stream')) return await fulfill(requestId, {}, 503);
      if (endpoint.endsWith('/scope-a/messages') && request.method === 'POST') {
        held.fallback = requestId;
        return;
      }
      if (endpoint.endsWith('/scope-b/messages/stream')) {
        const evidence = { available: true, observed_modalities: ['text'], expert_names: ['text'], expert_weights: [1],
          warnings: ['visual_quality_fallback_to_text'], probabilities: [.2, .6, .2] };
        const data = [
          ['user', { userMessage: message('b-user', '乙会话的新问题', 'user') }],
          ['delta', { text: '乙会话自己的回复' }],
          ['done', { aiMessage: { ...message('b-reply', '乙会话自己的回复'), sentiment: JSON.stringify({ innovation: evidence }) } }],
        ];
        return await fulfill(requestId, data.map(([k, v]) => `event: ${k}\ndata: ${JSON.stringify(v)}\n\n`).join(''), 200, 'text/event-stream');
      }
      if (endpoint.endsWith('/scope-a/messages')) {
        if (holdHistory && !held.history) {
          held.history = requestId;
          return;
        }
        const source = message('a-source', sourceQuote, 'user');
        const reply = { ...message('a-history', resumedHistory ? '甲会话刷新后的记录' : '甲会话历史'),
          sentiment: JSON.stringify({
            innovation: { available: false, reason: 'model_unavailable_or_artifact_mismatch' },
            support_state: { schema_version: 'support.v1', session_id: 'scope-a', revision: 1, goal: 'listen',
              declined: false, items: [{ id: 'quote', slot: 'concern', quote: sourceQuote, source_id: source.id,
                status: 'proposed', origin: 'user_message' }] },
          }) };
        return await fulfill(requestId, { messages: [source, reply], total: 2 });
      }
      if (endpoint.endsWith('/scope-b/messages')) return await fulfill(requestId, { messages: [message('b-history', '乙会话历史')], total: 1 });
      return await fulfill(requestId, {});
    } catch (error) { failures.push(String(error)); }
  };
  cdp.ws.on('message', observe);
  const wait = async (condition, messageText) => {
    for (let n = 0; n < 160; n++) { if (await condition()) return; await sleep(100); }
    throw new Error(`${messageText}\n${await cdp.eval("document.body.innerText.slice(-1800)")}`);
  };
  const has = value => cdp.eval(`document.body.innerText.includes(${JSON.stringify(value)})`);
  const navigate = async (id, title) => {
    await cdp.eval(`[...document.querySelectorAll('.ant-list-item')].find(item=>item.textContent.includes(${JSON.stringify(title)})).click()`);
    await wait(() => cdp.eval(`location.pathname.endsWith('/${id}')`), 'route did not change');
  };
  const send = async value => {
    await cdp.eval(`(()=>{const input=document.querySelector('.chat-composer input');Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(input,${JSON.stringify(value)});input.dispatchEvent(new Event('input',{bubbles:true}));})()`);
    await wait(() => cdp.eval("[...document.querySelectorAll('.chat-composer button')].some(b=>b.textContent==='发送'&&!b.disabled)"), 'send disabled');
    await cdp.eval("[...document.querySelectorAll('.chat-composer button')].find(b=>b.textContent==='发送').click()");
  };
  await goto(cdp, url + '/chat/scope-a?panel=fusion');
  await wait(() => has('甲会话历史'), 'chat did not load');
  const fusionFallback = () => cdp.eval("document.querySelector('[data-testid=fusion-turn-fallback]')?.innerText ?? ''");
  await wait(async () => (await fusionFallback()).includes(sourceQuote), 'unavailable fusion should show the saved current-turn quote');
  assert.match(await fusionFallback(), /图文分析暂时不可用/);
  const initialScripts = buildProbe ? await cdp.eval(`
    performance.getEntriesByType('resource').filter(item=>/\\/assets\\/[^?]+\\.js$/.test(item.name))
      .map(item=>({file:new URL(item.name).pathname.split('/').at(-1),bytes:item.decodedBodySize}))
  `) : null;
  if (initialScripts) assert.ok(initialScripts.length && initialScripts.every(item => item.bytes > 0));
  const tab = label => cdp.eval(`[...document.querySelectorAll('.ant-tabs-tab-btn')].find(b=>b.innerText===${JSON.stringify(label)}).click()`);
  await tab('持续陪伴');
  await wait(() => has('持续陪伴暂时无法读取'), 'malformed overview should only show local error');
  assert.equal(await has('甲会话历史'), true);
  supportHealthy = true;
  await cdp.eval(String.raw`[...document.querySelectorAll('[data-testid=personal-support-agent] button')].find(b=>b.textContent.replace(/\s/g,'')==='刷新').click()`);
  await wait(() => has('持续陪伴已关闭'), 'support overview did not recover after refresh');
  await tab('图文理解');
  await send('甲会话的问题');
  await wait(() => Boolean(held.fallback), 'fallback did not start');
  assert.equal(await has('等这一轮回复完成后'), true);
  assert.equal(await fusionFallback(), '');
  await navigate('scope-b', '演练会话乙');
  await wait(() => has('乙会话历史'), 'second chat did not load');
  assert.match(await fusionFallback(), /本轮暂无图文分析结果/);
  assert.doesNotMatch(await fusionFallback(), new RegExp(sourceQuote));
  await fulfill(held.fallback, {
    userMessage: message('old-user', '甲会话的问题', 'user'),
    aiMessage: message('old-assistant', '绝不应显示在乙会话的回复'),
  });
  await sleep(200);
  assert.equal(await has('绝不应显示在乙会话的回复'), false);
  assert.equal(await has('甲会话的问题'), false);
  await send('乙会话的新问题');
  await wait(() => has('乙会话自己的回复'), 'active chat cannot send');
  await wait(() => has('画面未采用'), 'text-only evidence did not render on current turn');
  assert.equal(await has('文字已采用'), true);

  holdHistory = true;
  await navigate('scope-a', '演练会话甲');
  await wait(() => Boolean(held.history), 'first history request did not start');
  await navigate('scope-b', '演练会话乙');
  await wait(() => has('乙会话历史'), 'second route did not load during older request');
  resumedHistory = true;
  await navigate('scope-a', '演练会话甲');
  await wait(() => has('甲会话刷新后的记录'), 'latest A history did not load');
  await fulfill(held.history, { messages: [message('a-old', '甲会话过期版本')], total: 1 });
  await sleep(200);
  assert.equal(await has('甲会话过期版本'), false);
  assert.equal(await has('甲会话刷新后的记录'), true);
  let callChunk = null;
  let deferredRoleRoutes = false;
  if (buildProbe === 'optimized') {
    assert.ok(initialScripts.every(item => !/^(VoiceCall|Admin|Consultant)/.test(item.file)));
    await goto(cdp, url + '/call/scope-a');
    await wait(() => cdp.eval('!!document.querySelector("[data-page=voice-call]")'), 'deferred call page did not load');
    callChunk = await cdp.eval(`
      performance.getEntriesByType('resource').map(item=>new URL(item.name).pathname.split('/').at(-1))
        .find(file=>file.startsWith('VoiceCall-'))
    `);
    assert.ok(callChunk);
    await injectAuth(cdp, { accessToken: 'scope-probe', refreshToken: 'scope-probe', user: { ...users, role: 'CONSULTANT' } });
    await goto(cdp, url + '/consultant');
    await wait(() => has('工作台概览'), 'deferred consultant dashboard did not load');
    assert.equal(await has('本页使用演示数据'), true);
    await injectAuth(cdp, { accessToken: 'scope-probe', refreshToken: 'scope-probe', user: { ...users, role: 'ADMIN' } });
    await goto(cdp, url + '/admin');
    await wait(() => has('数据概览'), 'deferred admin dashboard did not load');
    assert.equal(await has('暂无评分统计'), true);
    deferredRoleRoutes = true;
  }
  assert.deepEqual(failures, []);
  const result = { late_fallback_ignored: true, cyclic_navigation_ignores_old_load: true, active_stream_ok: true,
    malformed_support_response_isolated_and_retry_recovers: true, text_only_evidence_visible: true, missing_fusion_shows_turn_status: true,
    scope: 'real React and browser, fixture API' };
  fs.mkdirSync(output, { recursive: true });
  fs.writeFileSync(path.join(output, '会话隔离验证.json'), JSON.stringify(result, null, 2));
  if (initialScripts) {
    const bytes = initialScripts.reduce((total, item) => total + item.bytes, 0);
    fs.writeFileSync(path.join(output, `首屏-${buildProbe}.json`), JSON.stringify({
      route: 'cold /chat on production preview; API fixtures', total_js_bytes: bytes, scripts: initialScripts,
      call_chunk: callChunk, deferred_role_routes: deferredRoleRoutes, ...result,
    }, null, 2));
    console.log(`${buildProbe}: ${bytes} bytes of initial JavaScript`);
  }
  console.log(JSON.stringify(result, null, 2));
} catch (error) {
  console.error(JSON.stringify({ failures, browserErrors: browser.cdp.consoleErrors }, null, 2));
  throw error;
} finally { await browser.close(); }
process.exit(0);
