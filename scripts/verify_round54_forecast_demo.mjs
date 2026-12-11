/** 在真实浏览器执行离线演示并检查每一步的证据与归档。 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { goto, launchBrowser, REPO } from './lib/cdp.mjs';

const output = path.resolve(REPO, '../../..', '_国赛优化', 'round54');
const demo = path.join(output, '答辩演示.html');
const snapshots = [
  { label: 'projector', width: 1366, height: 768 },
  { label: 'desktop', width: 1920, height: 1080 },
  { label: 'mobile', width: 390, height: 844 },
];
const hash = createHash('sha256').update(fs.readFileSync(demo)).digest('hex');
const report = { file_sha256: hash, cases: [] };

for (const [i, shape] of snapshots.entries()) {
  const browser = await launchBrowser({
    port: 9550 + i, width: shape.width, height: shape.height, extraArgs: ['--disable-background-networking'],
  });
  try {
    const { cdp } = browser;
    const network = [];
    const start = Date.now();
    cdp.ws.on('message', raw => {
      const message = JSON.parse(raw);
      if (message.method === 'Network.requestWillBeSent') {
        const url = message.params.request.url;
        if (/^https?:/.test(url)) network.push(url);
      }
    });
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: shape.width, height: shape.height, deviceScaleFactor: 1, mobile: i === 2,
    });
    await cdp.send('Network.enable');
    await cdp.send('Network.emulateNetworkConditions', {
      offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0,
    });
    await goto(cdp, pathToFileURL(demo).href, { waitMs: 350 });
    await cdp.waitForText(text => text.includes('一场班级展示'));
    const readyMs = Date.now() - start;
    const text = id => cdp.eval(`document.getElementById(${JSON.stringify(id)}).innerText`);
    const click = selector => cdp.eval(`document.querySelector(${JSON.stringify(selector)}).click()`);
    const bounds = () => cdp.eval('document.documentElement.scrollWidth <= document.documentElement.clientWidth');
    const ledger = () => cdp.eval("[...document.querySelectorAll('[data-issued-horizon]')].map(el=>el.textContent)");
    const scoreCount = () => cdp.eval("document.querySelectorAll('[data-horizon]').length");
    assert.equal(await cdp.eval('navigator.onLine'), false);
    assert.equal(await bounds(), true);
    if (i === 0) assert.equal(await cdp.eval("document.querySelector('#ledger').getBoundingClientRect().bottom <= window.innerHeight"), true);
    assert.match(await text('event'), /第 1 版.*第 10 天/);
    assert.equal(await scoreCount(), 3);
    assert.match(await text('ledger'), /待到期/);
    const initial = await ledger();
    if (i === 0) await cdp.screenshot(path.join(output, '01-答辩起点.png'));
    await click('#advance');
    assert.match(await text('event'), /第 2 版.*第 14 天/);
    assert.match(await text('explanation'), /新日期/);
    assert.deepEqual(await ledger(), initial);
    await click('#advance');
    assert.match(await text('event'), /已撤回/);
    assert.match(await text('ledger'), /6\.5/);
    assert.match(await text('ledger'), /1\.8/);
    assert.deepEqual(await ledger(), initial);
    if (i === 0) await cdp.screenshot(path.join(output, '02-撤回和兑现.png'));
    await click('#advance');
    assert.doesNotMatch(await text('ledger'), /待到期/);
    assert.deepEqual(await ledger(), initial);
    await click('#advance');
    assert.equal(await cdp.eval("document.querySelector('#advance').disabled"), true);
    await click('#steps button:first-child');
    assert.match(await text('ledger'), /待到期/);
    assert.deepEqual(await ledger(), initial);
    await click('[data-scene="conflict"]');
    assert.match(await text('modality'), /文字 0\.79.*语音 0\.21.*暂不参与/);
    assert.match(await text('explanation'), /按你给出的心情分数/);
    if (i === 0) await cdp.screenshot(path.join(output, '03-文音冲突.png'));
    await click('#advance');
    assert.match(await text('modality'), /只保留文字/);
    await click('#advance');
    assert.match(await text('modality'), /没有文字或语音读数/);
    await click('#advance');
    assert.equal(await scoreCount(), 0);
    await click('[data-scene="sparse"]');
    assert.match(await text('no-forecast'), /没有自评/);
    assert.equal(await scoreCount(), 0);
    await click('#advance');
    assert.match(await text('no-forecast'), /不足三天/);
    await click('#advance');
    await click('#advance');
    assert.equal(await scoreCount(), 3);
    await click('#advance');
    assert.match(await text('ledger'), /当日缺失/);
    assert.equal(await scoreCount(), 0);
    assert.equal(await bounds(), true);
    if (i === 2) await cdp.screenshot(path.join(output, '04-窄屏缺失.png'));
    await click('#advance');
    assert.match(await text('no-forecast'), /不足三天/);
    assert.match(await text('ledger'), /当日缺失/);
    await click('#fisher summary');
    assert.match(await text('fisher'), /2\.31%/);
    assert.match(await text('fisher'), /3\.41%/);
    assert.match(await text('fisher'), /2\.13%/);
    await click('#stress summary');
    assert.match(await text('stress'), /8\.58.*9\.30.*8\.72/s);
    await click('#reset');
    assert.deepEqual(await ledger(), initial);
    assert.equal(await cdp.eval("document.querySelectorAll('details[open]').length"), 0);
    await cdp.send('Page.reload');
    await cdp.waitForText(value => value.includes('一场班级展示'));
    assert.deepEqual(await ledger(), initial);
    assert.equal(await scoreCount(), 3);
    assert.deepEqual(network, []);
    assert.deepEqual(cdp.consoleErrors, []);
    report.cases.push({ ...shape, offline: true, ready_ms: readyMs, requests: network.length, errors: cdp.consoleErrors.length });
  } finally {
    await browser.close();
  }
}
assert.equal(report.file_sha256, JSON.parse(fs.readFileSync(path.join(output, 'manifest.json'), 'utf8')).html_sha256);
fs.writeFileSync(path.join(output, 'browser_verification.json'), JSON.stringify(report, null, 2));
console.log(JSON.stringify(report, null, 2));
process.exit(0);
