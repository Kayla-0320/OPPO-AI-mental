import { spawn } from 'node:child_process';
import path from 'node:path';
import fs from 'node:fs';
import { AppError } from '../middlewares/errorHandler';

/** 同机Python直接处理长期记录，算法服务停止时仍能履行导出与删除。 */
export function longitudinalPrivacy(userId: string, action: 'export' | 'clear' | 'purge', cutoff?: Date): Promise<unknown> {
  const repo = path.resolve(__dirname, '../../..');
  const database = process.env.LONGITUDINAL_MEMORY_DB || path.join(repo, 'algorithm/assessment/outputs/event_memory.sqlite3');
  if (!process.env.LONGITUDINAL_BRIDGE_TOKEN && !fs.existsSync(database)) return Promise.resolve(null);
  const python = process.env.LONGITUDINAL_PYTHON || path.resolve(repo, '../../../.venv/Scripts/python.exe');
  const args = ['-m', 'assessment.longitudinal_admin', '--user-id', userId, '--action', action];
  if (cutoff) args.push('--cutoff', String(cutoff.getTime() / 1000));
  return new Promise((resolve, reject) => {
    const child = spawn(python, args, { cwd: path.join(repo, 'algorithm'), env: { ...process.env, PYTHONIOENCODING: 'utf-8' }, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    let output = ''; let tooLarge = false;
    const timer = setTimeout(() => { child.kill(); reject(new AppError('长期记录操作暂未完成，请稍后重试', 503)); }, 15000);
    child.stdout.on('data', chunk => { output += chunk.toString('utf8'); if (Buffer.byteLength(output) > 16 * 1024 * 1024) { tooLarge = true; child.kill(); } });
    child.stderr.resume();
    child.once('error', () => { clearTimeout(timer); reject(new AppError('长期记录服务暂不可用', 503)); });
    child.once('close', code => {
      clearTimeout(timer);
      if (code !== 0 || tooLarge) { reject(new AppError('长期记录操作暂未完成', 503)); return; }
      try { resolve(JSON.parse(output)); } catch { reject(new AppError('长期记录回执无效', 502)); }
    });
  });
}
