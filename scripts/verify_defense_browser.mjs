/** 用隔离账号走真实聊天、模型服务、记忆和活动接口。 */
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { launchBrowser, injectAuth, login, goto, REPO, sleep } from './lib/cdp.mjs';

const origin = process.env.AIC_DEFENSE_ORIGIN ?? 'http://localhost:5173';
const api = 'http://127.0.0.1:3000';
const compareForecast = process.env.AIC_DEFENSE_COMPARE === '1';
const conflictPage = path.resolve(REPO, '../../../_国赛优化/round55/答辩证据台.html');
const resultDir = process.env.AIC_DEFENSE_EVIDENCE_DIR
  ? path.resolve(process.env.AIC_DEFENSE_EVIDENCE_DIR)
  : path.resolve(REPO, '../../../_国赛优化/round47/browser');
const email = `defense-${randomUUID()}@example.test`;
const password = randomUUID();
const old = '班级展示时，我负责开场。';
const corrected = '班级展示时，我负责结尾。';
const register = await fetch(`${api}/api/auth/register`, {
  method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ email, password, nickname: '答辩演练' }),
});
assert.equal(register.status, 201);
const auth = await login(api, email, password);
const browser = await launchBrowser({ port: 9374, width: 1600, height: 1080 });
const { cdp } = browser;
let forecastComparison;
let conflictReplay;
fs.mkdirSync(resultDir, { recursive: true });

async function request(route, method = 'GET', body) {
  const response = await fetch(`${api}/api${route}`, {
    method, headers: { Authorization: `Bearer ${auth.accessToken}`, 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  assert.ok(response.ok, `${route} returned ${response.status}`);
  return (await response.json()).data;
}

async function click(selector, label) {
  const expression = `[...document.querySelectorAll(${JSON.stringify(selector)})].find(el =>
    el.getClientRects().length && !el.disabled && ${label === undefined ? 'true' : `el.textContent.replace(/\\s/g, '') === ${JSON.stringify(label)}`})`;
  for (let attempt = 0; attempt < 100; attempt++) {
    if (await cdp.eval(`(() => { const el = ${expression}; if (!el) return false; el.click(); return true; })()`)) return;
    await sleep(150);
  }
  throw new Error(`找不到操作 ${label ?? selector}`);
}

async function fill(selector, value) {
  await cdp.eval(`(() => {
    const el = document.querySelector(${JSON.stringify(selector)});
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), 'value').set.call(el, ${JSON.stringify(value)});
    el.dispatchEvent(new Event('input', { bubbles: true }));
  })()`);
}

async function send(input) {
  await fill('.chat-composer input', input);
  await click('.chat-composer button', '发送');
  await cdp.waitForText(t => t.includes(input), { timeoutMs: 25000 });
  const deadline = Date.now() + 90_000;
  while (Date.now() < deadline) {
    const conversation = await cdp.eval('location.pathname.split("/").at(-1)');
    if (conversation && conversation !== 'chat') {
      const { messages } = await request(`/consultation/conversations/${conversation}/messages`);
      const message = messages.at(-1);
      if (message?.role === 'assistant' && messages.at(-2)?.content === input) {
        return { conversation, content: message.content, metadata: JSON.parse(message.sentiment) };
      }
    }
    await sleep(450);
  }
  throw new Error('本轮回复未保存到会话');
}

async function capture(file) {
  await sleep(300);
  const image = await cdp.send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  fs.writeFileSync(path.join(resultDir, file), Buffer.from(image.data, 'base64'));
}

try {
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1600, height: 1080, deviceScaleFactor: 1, mobile: false });
  await injectAuth(cdp, auth);
  await goto(cdp, `${origin}/chat?focus=1&panel=memory`);
  await cdp.waitForText(t => t.includes('允许使用这些跨会话记录'));
  await click('[aria-label="跨会话记录"]');
  await cdp.waitForText(t => t.includes('自动保存每次心情自评'));
  await click('[aria-label="自动保存心情自评"]');
  await cdp.waitForText(t => t.includes('已保存 0 次自评'));
  await fill('[aria-label="记录话题"]', '班级展示');
  await fill('[aria-label="跨会话记录内容"]', old);
  await click('button', '添加记录');
  await cdp.waitForText(t => t.includes('已保存第 1 版'));
  const first = await send('想到班级展示我还有点紧张，我想先说说。');
  assert.equal(first.metadata.memory_references?.[0]?.version, 1);
  const second = await send('嗯，但想到有人陪我练，我放松了一些。');
  assert.equal(second.conversation, first.conversation);
  assert.equal(await cdp.eval('new URLSearchParams(location.search).get("focus")'), '1');
  assert.equal(await cdp.eval('document.querySelector(".gh-app__topstrip") === null'), true);
  const innovation = second.metadata.innovation;
  const context = innovation.turn_reference?.available ? innovation.turn_reference : innovation.context_reference;
  assert.equal(context?.history_count, 1);
  await click('[aria-label="打开图文理解面板"]');
  await cdp.waitForText(t => t.includes('结合前 1 轮') || t.includes('此前 1 条本人发言'));
  await capture('01-context.png');

  if (compareForecast) {
    const early = await request('/support-agent/multi-day-forecast?compare=1');
    assert.ok(early.forecasts.length === 2 && early.forecasts.every(row =>
      row.status === 'abstain' && row.comparison?.status === 'abstain'));
    const chatUrl = await cdp.eval('location.href');
    await goto(cdp, pathToFileURL(conflictPage).href);
    conflictReplay = [];
    for (const label of ['正确提示分歧', '漏报的分歧']) {
      await click('#cases button', label);
      const evidence = await cdp.eval(`(async () => {
        const audio = document.querySelector('audio');
        audio.muted = true;
        await audio.play();
        await new Promise(resolve => setTimeout(resolve, 200));
        return { score: document.querySelector('#score').textContent, duration: audio.duration,
          playbackTime: audio.currentTime };
      })()`);
      assert.ok(evidence.duration > 1 && evidence.playbackTime > 0);
      conflictReplay.push({ label, ...evidence });
    }
    assert.deepEqual(conflictReplay.map(row => row.score), ['0.5476', '0.4999']);
    await capture('01b-conflict-replay.png');
    await goto(cdp, chatUrl);
  }

  await click('[aria-label="打开跨会话记录面板"]');
  await click('button', '修改');
  await fill('[aria-label="跨会话记录内容"]', corrected);
  await click('button', '保存修改');
  await cdp.waitForText(t => t.includes('已保存第 2 版'));
  await click('[aria-label="开始新对话"]');
  const next = await send('你还记得班级展示时，我负责哪个环节吗？');
  assert.notEqual(next.conversation, first.conversation);
  assert.equal(next.metadata.memory_references?.[0]?.version, 2);
  assert.equal(next.content, `你保存的记录写着「${corrected}」`);
  await click('button', '查看本轮记忆召回');
  await cdp.waitForText(t => t.includes('本轮记忆召回') && t.includes(corrected));
  assert.equal(await cdp.eval(`document.querySelector('[aria-label="本轮记忆召回"]').innerText.includes(${JSON.stringify(old)})`), false);
  await capture('02-corrected-memory.png');

  await request('/mood/checkin', 'POST', { mood: 'neutral', score: compareForecast ? 6 : 5 });
  await click('[aria-label="打开持续陪伴面板"]');
  await click('button', '开启持续陪伴');
  if (compareForecast) {
    execFileSync(process.execPath, ['--import', './server/node_modules/tsx/dist/loader.mjs',
      'scripts/seed_defense_forecast.ts', auth.user.id, email], { cwd: REPO, windowsHide: true });
    const baseline = await request('/support-agent/multi-day-forecast');
    const compared = await request('/support-agent/multi-day-forecast?compare=1');
    assert.equal(compared.forecasts.length, 2);
    assert.deepEqual(compared.forecasts.map(({ comparison, ...forecast }) => forecast), baseline.forecasts);
    await click('button', '新旧算法对照');
    await cdp.waitForText(text => text.includes('同一批自评、同一目标日、同一经验范围'));
    forecastComparison = compared.forecasts.map(row => {
      assert.equal(row.status, 'experimental');
      assert.equal(row.comparison.method, 'personal_majority_v1');
      assert.notEqual(row.comparison.score, row.score);
      assert.ok(row.comparison.score >= row.errorBand.low && row.comparison.score <= row.errorBand.high);
      return { horizon: row.horizon, baseline: row.score, candidate: row.comparison.score,
        range: [row.errorBand.low, row.errorBand.high] };
    });
    for (const row of forecastComparison) {
      const selector = `[data-testid="forecast-comparison-${row.horizon}"]`;
      const text = await cdp.eval(`document.querySelector(${JSON.stringify(selector)}).innerText`);
      assert.ok(text.includes(`原算法 ${row.baseline}/10`) && text.includes(`新算法 ${row.candidate}/10`), text);
    }
    const receipt = await cdp.eval(String.raw`(async () => {
      const create = URL.createObjectURL;
      const click = HTMLAnchorElement.prototype.click;
      let saved;
      try {
        URL.createObjectURL = blob => { saved = blob; return create(blob); };
        HTMLAnchorElement.prototype.click = () => {};
        [...document.querySelectorAll('button')].find(button => button.textContent.replace(/\s/g, '') === '保存本次参考').click();
        return JSON.parse(await saved.text());
      } finally {
        URL.createObjectURL = create;
        HTMLAnchorElement.prototype.click = click;
      }
    })()`);
    assert.equal(receipt.schema, 'personal_mood_forecast_receipt.v1');
    assert.ok(Number.isFinite(Date.parse(receipt.issuedAt)));
    assert.deepEqual(receipt.forecasts, compared.forecasts);
    await cdp.eval("document.querySelector('[data-testid=forecast-comparison-7]').scrollIntoView({block:'nearest'})");
    await capture('02b-forecast-comparison.png');
  }
  await cdp.waitForText(t => t.includes('接受建议'));
  await click('button', '接受建议');
  await click('button', '开始练习');
  await cdp.waitForText(t => t.includes('正在进行'));
  assert.equal((await request('/support-agent')).state.actions.at(-1).status, 'running');
  const countdown = () => cdp.eval("document.querySelector('[data-testid=personal-support-agent] [aria-live=polite]')?.innerText");
  if (compareForecast) {
    const before = await countdown();
    assert.match(before, /\d+ 秒/);
    await sleep(1200);
    assert.notEqual(await countdown(), before);
  }
  await capture('03-support-running.png');
  await click('button', '关闭持续陪伴');
  await cdp.waitForText(t => t.includes('最近的支持活动已取消'));
  const revoked = await request('/support-agent');
  assert.equal(revoked.state.enabled, false);
  assert.equal(revoked.state.background.nextRunAt, null);
  assert.equal(revoked.state.actions.at(-1).status, 'cancelled');
  assert.equal(revoked.suggestionEligible, false);
  if (compareForecast) assert.equal(await countdown(), undefined);
  await capture('04-support-revoked.png');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await cdp.waitForText(t => t.includes('持续陪伴已关闭'));
  assert.equal(await cdp.eval('document.documentElement.scrollWidth <= innerWidth + 1'), true);
  await capture('05-support-mobile.png');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1600, height: 1080, deviceScaleFactor: 1, mobile: false });

  await click('[aria-label="打开跨会话记录面板"]');
  await click('[aria-label="跨会话记录"]');
  await cdp.waitForText(t => t.includes('允许使用这些跨会话记录') && !t.includes('自动保存每次心情自评'));
  assert.equal((await request('/longitudinal/memory')).items.length, 0);
  if (compareForecast) {
    assert.deepEqual(await request('/support-agent/multi-day-forecast?compare=1'), { enabled: false, forecasts: [] });
  }
  assert.equal(await cdp.eval('document.querySelector(\'[aria-label="本轮记忆召回"]\') === null'), true);
  const afterRevoke = await send('你记得班级展示的分工吗？');
  assert.equal(afterRevoke.conversation, next.conversation);
  assert.equal(afterRevoke.metadata.memory_references, null);
  assert.ok(afterRevoke.content.includes('没有找到') && !afterRevoke.content.includes('负责结尾'));
  await capture('06-memory-after-revoke.png');
  const result = {
    passed: true, account: 'synthetic isolated rehearsal', sameSessionHistoryCount: 1, correctedVersion: 2,
    memoryReply: next.content, replies: [first.content, second.content, next.content],
    supportRevoked: true, supportReceipt: 'cancelled', memoryRevoked: true,
    sameSessionReplyAfterRevocation: afterRevoke.content, forecastComparison, conflictReplay, consoleErrors: cdp.consoleErrors,
  };
  fs.writeFileSync(path.join(resultDir, 'verification.json'), JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result, null, 2));
} catch (error) {
  await cdp.screenshot(path.join(resultDir, 'failure.png')).catch(() => undefined);
  console.error(cdp.consoleErrors);
  throw error;
} finally {
  await browser.close();
}
process.exit(0);
