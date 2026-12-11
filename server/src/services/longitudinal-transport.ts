import { spawn } from 'node:child_process';
import path from 'node:path';
import { AppError } from '../middlewares/errorHandler';

/** 网络故障时在同机执行相同受保护接口；不改变身份或数据时间。 */
async function localRequest(userId: string, route: string, method: string, body?: Record<string, unknown>): Promise<unknown> {
  const repo = path.resolve(__dirname, '../../..');
  const python = process.env.LONGITUDINAL_PYTHON || path.resolve(repo, '../../../.venv/Scripts/python.exe');
  return new Promise((resolve, reject) => {
    const child = spawn(python, ['-m', 'assessment.longitudinal_bridge', '--user-id', userId, '--route', route, '--method', method],
      { cwd: path.join(repo, 'algorithm'), env: { ...process.env, PYTHONIOENCODING: 'utf-8' }, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
    let text = ''; let size = 0;
    child.stdout.setEncoding('utf8');
    const timer = setTimeout(() => { child.kill(); reject(new AppError('连续记录尚未完成', 503)); }, 15000);
    child.stdout.on('data', (value: string) => { size += Buffer.byteLength(value, 'utf8'); if (size > 16 * 1024 * 1024) child.kill(); else text += value; });
    child.stderr.resume(); child.stdin.end(JSON.stringify(body || {}));
    child.once('error', () => { clearTimeout(timer); reject(new AppError('连续记录服务暂不可用', 503)); });
    child.once('close', code => {
      clearTimeout(timer);
      if (code !== 0) { reject(new AppError('连续记录服务暂不可用', 503)); return; }
      try {
        const result = JSON.parse(text) as { status: number; body: Record<string, unknown> };
        if (result.status >= 400) reject(new AppError(typeof result.body.detail === 'string' ? result.body.detail : '记录请求未完成', result.status));
        else resolve(result.body);
      } catch { reject(new AppError('记录回执无效', 502)); }
    });
  });
}

export async function longitudinalRequest(userId: string, route: string, method = 'GET', body?: Record<string, unknown>): Promise<unknown> {
  const token = process.env.LONGITUDINAL_BRIDGE_TOKEN;
  if (!token) throw new AppError('跨会话记录暂未启用', 503);
  const base = process.env.ALGORITHM_API_URL || 'http://127.0.0.1:8001';
  const suffix = method === 'GET' || method === 'DELETE' ? `${route.includes('?') ? '&' : '?'}user_id=${encodeURIComponent(userId)}` : '';
  let response: globalThis.Response;
  try {
    response = await fetch(`${base}/api/v1/longitudinal${route}${suffix}`, {
      method, headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` }, signal: AbortSignal.timeout(4000),
      ...(body ? { body: JSON.stringify({ ...body, user_id: userId }) } : {}),
    });
  } catch {
    if (!['127.0.0.1', 'localhost', '[::1]'].includes(new URL(base).hostname)) throw new AppError('远端连续记录暂不可用', 503);
    return localRequest(userId, route, method, body);
  }
  const raw = await response.text();
  if (Buffer.byteLength(raw, 'utf8') > 16 * 1024 * 1024) throw new AppError('记录响应过大', 502);
  let data: Record<string, unknown>;
  try { data = JSON.parse(raw) as Record<string, unknown>; } catch { throw new AppError('记录回执无效', 502); }
  if (!response.ok) throw new AppError(typeof data.detail === 'string' ? data.detail : '记录服务暂不可用', response.status);
  return data;
}
