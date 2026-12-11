#!/usr/bin/env node
/**
 * 一键启动（不含 TTS）：数据库 :5432 → 算法 :8001 → 后端 :3000 → 前端 :5173
 *
 * 为什么不复用 start-all.mjs：
 *   start-all 会拉起 TTS(:8002)，那是内存大户（约 12 GB 提交内存）；
 *   日常调试、答辩彩排只跑文本链路时，没必要把 TTS 拉起来。
 *
 * 用法：
 *   node start-no-tts.mjs              启动（已在跑的服务自动跳过）
 *   node start-no-tts.mjs --status     只看四端状态
 *   node start-no-tts.mjs --stop       停止 8001/3000/5173（数据库容器保留）
 *   node start-no-tts.mjs --force      端口被占用时先结束占用进程再启动
 *   node start-no-tts.mjs --dry-run    只打印将要执行的命令
 *   node start-no-tts.mjs --skip-db    不碰数据库（纯前端/算法调试，登录会 500）
 */
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, openSync } from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { cpuAlgorithmEnv } from './scripts/lib/algo-cpu.mjs';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const HOST = '127.0.0.1';
const PORTS = { db: 5432, algo: 8001, api: 3000, web: 5173 };
const LOG_DIR = path.join(ROOT, 'logs', 'no-tts');
const DB_CONTAINER = process.env.AIC_DB_CONTAINER || 'mh-postgres';
const DB_NAME = process.env.AIC_DB_NAME || 'mental_health';
const DB_PASSWORD = process.env.AIC_DB_PASSWORD || 'postgres123';
const PYTHON = process.env.ALGORITHM_PYTHON || path.join(ROOT, '.venv', 'Scripts', 'python.exe');

const argv = new Set(process.argv.slice(2));
const FORCE = argv.has('--force');
const DRY = argv.has('--dry-run');
const C = {
  grn: (s) => `\x1b[32m${s}\x1b[0m`, red: (s) => `\x1b[31m${s}\x1b[0m`,
  yel: (s) => `\x1b[33m${s}\x1b[0m`, gry: (s) => `\x1b[90m${s}\x1b[0m`, bold: (s) => `\x1b[1m${s}\x1b[0m`,
};
const step = (s) => console.log(`\n${C.bold('▶ ' + s)}`);
const say = (s) => console.log(`  ${C.gry('·')} ${s}`);
const ok = (s) => console.log(`  ${C.grn('✓')} ${s}`);
const bad = (s) => console.log(`  ${C.red('✗')} ${s}`);
const warn = (s) => console.log(`  ${C.yel('!')} ${s}`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function portOpen(port, host = HOST) {
  return new Promise((resolve) => {
    const socket = net.connect({ port, host });
    const done = (v) => { socket.destroy(); resolve(v); };
    socket.setTimeout(700);
    socket.once('connect', () => done(true));
    socket.once('timeout', () => done(false));
    socket.once('error', () => done(false));
  });
}

async function waitPort(port, timeoutMs, label, host = HOST) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    if (await portOpen(port, host)) return true;
    await sleep(1000);
  }
  bad(`${label} :${port} ${Math.round(timeoutMs / 1000)} 秒内未就绪`);
  return false;
}

async function httpOk(url, timeoutMs = 4000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, { signal: controller.signal });
    return { ok: response.ok, status: response.status, json: response.ok ? await response.json() : null };
  } catch (error) {
    return { ok: false, error: String(error?.message || error) };
  } finally { clearTimeout(timer); }
}

async function waitHttp(url, timeoutMs) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    const result = await httpOk(url, 3000);
    if (result.ok) return true;
    await sleep(1200);
  }
  return false;
}

function pidsOnPort(port) {
  const out = spawnSync('netstat', ['-ano', '-p', 'TCP'], { encoding: 'utf8', windowsHide: true }).stdout || '';
  const found = new Set();
  for (const line of out.split(/\r?\n/)) {
    const cells = line.trim().split(/\s+/);
    if (cells.length < 5 || cells[3] !== 'LISTENING') continue;
    if (!cells[1].endsWith(`:${port}`)) continue;
    if (/^\d+$/.test(cells[4])) found.add(Number(cells[4]));
  }
  found.delete(process.pid);
  return [...found];
}

function killPort(port) {
  const pids = pidsOnPort(port);
  if (!pids.length) return false;
  for (const pid of pids) {
    if (DRY) { say(`[dry-run] taskkill /PID ${pid} /T /F`); continue; }
    spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true });
  }
  return true;
}

function dockerAvailable() {
  return spawnSync('docker', ['info', '--format', '{{.ServerVersion}}'], { encoding: 'utf8', windowsHide: true }).status === 0;
}

function dbAnswers() {
  const result = spawnSync('docker', ['exec', DB_CONTAINER, 'psql', '-U', 'postgres', '-d', DB_NAME, '-tAc', 'SELECT 1'],
    { encoding: 'utf8', windowsHide: true, timeout: 20000 });
  return result.status === 0 && (result.stdout || '').trim() === '1';
}

function startDockerDesktop() {
  const candidates = [
    process.env.AIC_DOCKER_DESKTOP,
    process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, 'Programs', 'DockerDesktop', 'Docker Desktop.exe') : null,
    'C:\\Program Files\\Docker\\Docker\\Docker Desktop.exe',
  ].filter(Boolean);
  const exe = candidates.find((candidate) => existsSync(candidate));
  if (!exe) return false;
  spawn(exe, ['--minimized'], { detached: true, stdio: 'ignore', windowsHide: true }).unref();
  return true;
}

const exits = new Map();

function launch(name, command, args, cwd, extraEnv = {}) {
  if (DRY) {
    say(`[dry-run] cd "${cwd}" && ${command} ${args.join(' ')}`);
    say(`[dry-run] 日志 → ${path.join(LOG_DIR, `${name}.log`)}`);
    return;
  }
  const handles = logHandles(name);
  let child;
  try {
    child = spawn(command, args, {
      cwd, detached: true, windowsHide: true, stdio: ['ignore', handles.out, handles.err],
      env: { ...process.env, ...extraEnv },
    });
  } catch (error) {
    bad(`${name} 启动失败：${error.message}`);
    return;
  }
  child.on('error', (error) => warn(`${name} 进程错误：${error.message}`));
  child.on('exit', (code) => exits.set(name, code));
  if (!child.pid) { bad(`${name} 未能启动`); return; }
  child.unref();
}

/** 启动后 3 秒内非零退出，多半是缺依赖/权限，直接报错而不是干等 90 秒。 */
async function failedFast(name) {
  await sleep(3000);
  if (!exits.has(name)) return false;
  const code = exits.get(name);
  if (code === 0) return false;
  bad(`${name} 启动后立即退出（code=${code}）`);
  tail(name);
  return true;
}

/**
 * 打开日志句柄。某些受限环境不允许新建目录/文件，这时退化为不落日志，
 * 绝不能让日志问题拦住服务启动。
 */
function logHandles(name) {
  for (const dir of [LOG_DIR, path.join(ROOT, 'logs')]) {
    try {
      if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
      const out = openSync(path.join(dir, `${name}.log`), 'a');
      const err = openSync(path.join(dir, `${name}.err.log`), 'a');
      return { out, err, dir };
    } catch { /* 换下一个目录 */ }
  }
  warn(`${name}：日志目录不可写，本服务日志将不落盘（不影响启动）`);
  return { out: 'ignore', err: 'ignore', dir: null };
}

function tail(name, lines = 12) {
  const file = path.join(LOG_DIR, `${name}.err.log`);
  if (!existsSync(file)) return;
  console.log(`  ${C.gry(`---- ${name} 最后 ${lines} 行 ----`)}`);
  const text = spawnSync('powershell.exe', ['-NoProfile', '-Command', `Get-Content -Path '${file}' -Tail ${lines}`],
    { encoding: 'utf8', windowsHide: true }).stdout || '';
  for (const line of text.split(/\r?\n/).filter(Boolean)) console.log(`  ${C.gry(line)}`);
}

async function ensureDb() {
  step(`① PostgreSQL :${PORTS.db}`);
  if (dbAnswers()) { ok(`已就绪（容器 ${DB_CONTAINER} 应答正常）`); return true; }
  if (DRY) { say(`[dry-run] docker start ${DB_CONTAINER}（必要时先启动 Docker Desktop 并新建容器）`); return true; }
  if (!dockerAvailable()) {
    warn('Docker daemon 未运行，尝试启动 Docker Desktop（首次约 30–90 秒）…');
    if (!startDockerDesktop()) { bad('找不到 Docker Desktop，请手动启动后重跑'); return false; }
    const waitSec = Number(process.env.AIC_DOCKER_WAIT_SEC || 300);
    const end = Date.now() + waitSec * 1000;
    let waited = 0;
    while (Date.now() < end && !dockerAvailable()) {
      await sleep(5000);
      waited += 5;
      if (waited % 30 === 0) say(`仍在等待 Docker daemon… 已 ${waited} 秒（上限 ${waitSec} 秒，可用 AIC_DOCKER_WAIT_SEC 调整）`);
    }
    if (!dockerAvailable()) {
      bad(`等待 Docker daemon 超时（${waitSec} 秒）—— 请手动打开 Docker Desktop 后重跑`);
      return false;
    }
    ok('Docker daemon 就绪');
  }
  const started = spawnSync('docker', ['start', DB_CONTAINER], { encoding: 'utf8', windowsHide: true });
  if (started.status !== 0 && /no such container/i.test(`${started.stdout}${started.stderr}`)) {
    warn(`容器 ${DB_CONTAINER} 不存在，按默认配置新建…`);
    const created = spawnSync('docker', ['run', '-d', '--name', DB_CONTAINER, '--restart', 'unless-stopped',
      '-e', `POSTGRES_PASSWORD=${DB_PASSWORD}`, '-e', `POSTGRES_DB=${DB_NAME}`,
      '-p', `${PORTS.db}:5432`, 'postgres:16'], { encoding: 'utf8', windowsHide: true });
    if (created.status !== 0) { bad(`创建容器失败：${`${created.stdout}${created.stderr}`.trim()}`); return false; }
  }
  const end = Date.now() + 120000;
  while (Date.now() < end) {
    if (dbAnswers()) { ok(`已就绪（容器 ${DB_CONTAINER}，库 ${DB_NAME}）`); return true; }
    await sleep(3000);
  }
  bad(`数据库 120 秒内未应答查询（排查：docker logs ${DB_CONTAINER}）`);
  return false;
}

async function ensureAlgo() {
  step(`② 算法服务 :${PORTS.algo}`);
  if (await portOpen(PORTS.algo)) {
    if (FORCE) { warn('端口被占用，--force 先结束占用者'); killPort(PORTS.algo); await sleep(2500); }
    else {
      const health = await httpOk(`http://${HOST}:${PORTS.algo}/health`, 5000);
      if (health.ok) { ok('已在运行且健康'); return true; }
      ok('已在监听（/health 未通过，可能仍在加载模型）'); return true;
    }
  }
  if (!existsSync(PYTHON)) { bad(`找不到解释器 ${PYTHON}`); return false; }
  say(`解释器 ${PYTHON}`);
  launch('algo', PYTHON, ['-m', 'uvicorn', 'main:app', '--host', HOST, '--port', String(PORTS.algo)],
    path.join(ROOT, 'algorithm'), {
      ...cpuAlgorithmEnv(PYTHON),
      ALGORITHM_PRELOAD: process.env.ALGORITHM_PRELOAD || '0',
    });
  if (DRY) return true;
  if (!(await waitPort(PORTS.algo, 180000, '算法服务'))) { tail('algo'); return false; }
  if (await waitHttp(`http://${HOST}:${PORTS.algo}/health`, 60000)) ok('已就绪（/health 通过）');
  else ok('端口已就绪（/health 未及时返回，模型可能仍在加载）');
  return true;
}

async function ensureApi() {
  step(`③ Node 后端 :${PORTS.api}`);
  if (await portOpen(PORTS.api)) {
    if (FORCE) { warn('端口被占用，--force 先结束占用者'); killPort(PORTS.api); await sleep(2500); }
    else { ok('已在监听'); return true; }
  }
  const tsx = path.join(ROOT, 'server', 'node_modules', 'tsx', 'dist', 'cli.mjs');
  if (!existsSync(tsx)) { bad(`缺少 tsx：${tsx}（先在 server 目录 npm install）`); return false; }
  launch('api', process.execPath, [tsx, 'watch', 'src/app.ts'], path.join(ROOT, 'server'));
  if (DRY) return true;
  if (await failedFast('api')) return false;
  const end = Date.now() + 90000;
  while (Date.now() < end) {
    const health = await httpOk(`http://${HOST}:${PORTS.api}/api/health`, 3000);
    if (health.ok && health.json?.status === 'ok') { ok('已就绪（/api/health => ok）'); return true; }
    await sleep(1500);
  }
  bad(':3000 90 秒内未通过健康检查'); tail('api');
  return false;
}

async function ensureWeb() {
  step(`④ Vite 前端 :${PORTS.web}`);
  if (await portOpen(PORTS.web, 'localhost')) {
    if (FORCE) { warn('端口被占用，--force 先结束占用者'); killPort(PORTS.web); await sleep(2500); }
    else { ok('已在监听'); return true; }
  }
  const vite = path.join(ROOT, 'client', 'node_modules', 'vite', 'bin', 'vite.js');
  if (!existsSync(vite)) { bad(`缺少 vite：${vite}（先在 client 目录 npm install）`); return false; }
  launch('web', process.execPath, [vite, '--port', String(PORTS.web), '--strictPort'], path.join(ROOT, 'client'));
  if (DRY) return true;
  if (await failedFast('web')) return false;
  if (await waitPort(PORTS.web, 90000, '前端', 'localhost')) { ok(`已就绪（http://localhost:${PORTS.web}）`); return true; }
  tail('web');
  return false;
}

async function status() {
  const rows = [
    ['数据库', PORTS.db, dbAnswers()],
    ['算法  ', PORTS.algo, await portOpen(PORTS.algo)],
    ['后端  ', PORTS.api, await portOpen(PORTS.api)],
    ['前端  ', PORTS.web, await portOpen(PORTS.web, 'localhost')],
  ];
  console.log('');
  for (const [name, port, up] of rows) {
    console.log(`  ${name} :${String(port).padEnd(6)} ${up ? C.grn('就绪') : C.gry('未就绪')}`);
  }
  console.log('');
}

function stopAll() {
  step('停止 8001 / 3000 / 5173（数据库容器保留）');
  for (const port of [PORTS.algo, PORTS.api, PORTS.web]) {
    if (killPort(port)) ok(`已停止 :${port}`);
    else say(`:${port} 本来没在监听`);
  }
  console.log(`\n提示：需要连数据库一起停，执行 docker stop ${DB_CONTAINER}`);
}

async function main() {
  if (argv.has('--status')) return status();
  if (argv.has('--stop')) return stopAll();
  console.log(`\n${'─'.repeat(62)}`);
  console.log(`  ${C.bold('青少年 AI 心理健康平台')}  ${C.gry('无 TTS 启动 · db / algo / api / web')}`);
  console.log(`${'─'.repeat(62)}`);
  if (DRY) say('dry-run：只打印命令，不启动任何进程');

  const result = { db: false, algo: false, api: false, web: false };
  const skipDb = argv.has('--skip-db');
  if (skipDb) { step(`① PostgreSQL :${PORTS.db}`); warn('按 --skip-db 跳过 Docker 管理；登录使用后端配置的 PostgreSQL'); }
  else {
    result.db = await ensureDb();
    if (!result.db) say('数据库未就绪 —— 登录与落库接口会 500，其余照常拉起');
  }
  result.algo = await ensureAlgo();
  result.api = await ensureApi();
  result.web = await ensureWeb();

  console.log(`\n${'─'.repeat(62)}`);
  if (DRY) {
    say('dry-run 结束：以上是将会执行的命令，没有启动或结束任何进程');
    console.log(`${'─'.repeat(62)}\n`);
    process.exit(0);
  }
  const label = { db: '数据库', algo: '算法  ', api: '后端  ', web: '前端  ' };
  for (const key of ['db', 'algo', 'api', 'web']) {
    if (key === 'db' && skipDb) { console.log(`  ${C.yel('-')} ${label[key]} 已跳过（--skip-db）`); continue; }
    console.log(`  ${result[key] ? C.grn('✓') : C.red('✗')} ${label[key]} ${result[key] ? '' : '未就绪'}`);
  }
  console.log(`${'─'.repeat(62)}`);
  console.log(`  浏览器打开  ${C.bold(`http://localhost:${PORTS.web}`)}`);
  console.log(`  演示账号    admin@mental.com / consultant@mental.com / patient@mental.com   密码 123456`);
  console.log(`  日志目录    ${LOG_DIR}`);
  console.log(`  停止命令    node start-no-tts.mjs --stop`);
  console.log(`${'─'.repeat(62)}\n`);
  process.exit(((skipDb || result.db) && result.algo && result.api && result.web) ? 0 : 1);
}

main().catch((error) => { bad(`启动出错：${error?.stack || error}`); process.exit(1); });
