/** 断网浏览器验证单文件、实录播放和嵌入的锁定预测回放。 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { goto, launchBrowser, REPO, sleep } from './lib/cdp.mjs';

const output = path.resolve(REPO, '../../..', '_国赛优化', 'round55');
const html = path.join(output, '答辩证据台.html');
const audit = JSON.parse(fs.readFileSync(path.join(output, '证据台校验.json'), 'utf8'));
assert.equal(createHash('sha256').update(fs.readFileSync(html)).digest('hex'), audit.html_sha256);
const browser = await launchBrowser({ port: 9557, width: 1366, height: 768, extraArgs: ['--disable-background-networking'] });
try {
  const { cdp } = browser;
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1366, height: 768, deviceScaleFactor: 1, mobile: false });
  const remote = [];
  cdp.ws.on('message', raw => {
    const r = JSON.parse(raw);
    if (r.method === 'Network.requestWillBeSent' && /^https?:/.test(r.params.request.url)) remote.push(r.params.request.url);
  });
  await cdp.send('Network.enable');
  await cdp.send('Network.emulateNetworkConditions', {
    offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0,
  });
  await goto(cdp, pathToFileURL(html).href, { waitMs: 350 });
  assert.equal(await cdp.eval('navigator.onLine'), false);
  assert.match(await cdp.eval("document.querySelector('#overview').innerText"), /命中 2 条、误报 1 条/);
  const playback = [];
  for (const [i, row] of audit.cases.entries()) {
    const result = await cdp.eval(`(async()=>{document.querySelectorAll('#cases button')[${i}].click();const audio=document.querySelector('audio');audio.muted=true;await audio.play();await new Promise(r=>setTimeout(r,200));return {score:document.querySelector('#score').textContent,decision:document.querySelector('#decision').textContent,duration:audio.duration,progress:audio.currentTime};})()`);
    assert.equal(result.score, row.score.toFixed(4));
    assert.equal(result.decision, row.alert ? '提示分歧' : '未提示');
    assert.ok(result.duration > 1 && result.progress > 0);
    playback.push({ id: row.id, duration_s: result.duration });
  }
  await cdp.eval("document.querySelector('#cases button').click();document.querySelector('audio').muted=false");
  await cdp.screenshot(path.join(output, '01-录音对照.png'));
  await cdp.eval("document.querySelector('#show-forecast').click()");
  await sleep(400);
  const ready = await cdp.eval("document.querySelector('#forecast').contentDocument.body.innerText");
  assert.match(ready, /离线模拟/);
  const replay = await cdp.eval(`(()=>{const doc=document.querySelector('#forecast').contentDocument;for(let i=0;i<2;i++)doc.querySelector('#advance').click();return doc.querySelector('#ledger').textContent;})()`);
  assert.match(replay, /4\.7\s*6\.5\s*1\.8/);
  assert.equal(await cdp.eval(`(()=>{const frame=document.querySelector('#forecast');return frame.contentDocument.querySelector('#ledger').getBoundingClientRect().bottom<=frame.clientHeight;})()`), true);
  await cdp.screenshot(path.join(output, '02-预测回放.png'));
  await cdp.eval("document.querySelector('#show-audio').click()");
  assert.equal(await cdp.eval("document.querySelector('audio').paused"), true);
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  assert.equal(await cdp.eval('document.documentElement.scrollWidth <= document.documentElement.clientWidth'), true);
  assert.deepEqual(remote, []);
  assert.deepEqual(cdp.consoleErrors, []);
  const result = { html_sha256: audit.html_sha256, offline: true, external_requests: 0, page_errors: 0, playback, forecast_archive_ok: true };
  fs.writeFileSync(path.join(output, '离线演练验证.json'), JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result, null, 2));
} finally { await browser.close(); }
process.exit(0);
