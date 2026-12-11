import assert from 'node:assert/strict';
import { eventInput, longitudinalRequest } from '../server/src/routes/longitudinal.routes';

async function main(): Promise<void> {
  assert.equal(eventInput.safeParse({ fact: '准备考试', topic: '学业', user_id: 'other' }).success, false);
  assert.equal(eventInput.safeParse({ fact: '准备考试', topic: '学业', expectedVersion: -1 }).success, false);
  const before = process.env.LONGITUDINAL_BRIDGE_TOKEN;
  const original = globalThis.fetch;
  try {
    process.env.LONGITUDINAL_BRIDGE_TOKEN = 'local-verification-token';
    const calls: { url: string; body: Record<string, unknown> | null }[] = [];
    globalThis.fetch = (async (url, options) => {
      calls.push({ url: String(url), body: options?.body ? JSON.parse(String(options.body)) as Record<string, unknown> : null });
      return new Response(JSON.stringify({ enabled: true }), { status: 200 });
    }) as typeof fetch;
    await longitudinalRequest('owner', '/memory', 'POST', { user_id: 'attacker', fact: '考试' });
    await longitudinalRequest('owner', '/memory');
    assert.equal(calls[0].body?.user_id, 'owner');
    assert.ok(calls[1].url.endsWith('?user_id=owner'));
    delete process.env.LONGITUDINAL_BRIDGE_TOKEN;
    await assert.rejects(longitudinalRequest('owner', '/memory'));
  } finally {
    globalThis.fetch = original;
    if (before === undefined) delete process.env.LONGITUDINAL_BRIDGE_TOKEN; else process.env.LONGITUDINAL_BRIDGE_TOKEN = before;
  }
  console.log('longitudinal bridge: strict payload, owner injection and default-closed checks passed');
}
void main();
