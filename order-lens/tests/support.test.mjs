import test from 'node:test';
import assert from 'node:assert/strict';
import { orders, resolveQuestion } from '../src/support.mjs';

const run = (question, index = 0, opts = {}) =>
  resolveQuestion({ question, order: orders[index], ...opts });
function provider(first, last) {
  let count = 0;
  return {
    providerId: 'test',
    model: 'mock',
    async chat() {
      const result = count++ === 0 ? first : last;
      const message =
        typeof result === 'string'
          ? { content: result }
          : { content: '', toolCalls: [{ id: 't', ...result }] };
      return {
        message: { role: 'assistant', ...message },
        model: 'mock',
        finishReason: message.toolCalls ? 'toolCalls' : 'stop',
      };
    },
  };
}

test('missing ETA never becomes a promise', async () => {
  const result = await run('Will it arrive tomorrow?');
  assert.equal(result.code, 'NO_DATE');
  assert.doesNotMatch(result.reply, /tomorrow|\d/);
});
test('the carrier estimate is explicitly tentative', async () => {
  const result = await run('Where is my order?', 1);
  assert.equal(result.code, 'ESTIMATE');
  assert.match(result.reply, /estimates delivery on 30 Dec 2026/);
});
test('French refund response reads the correct amount', async () => {
  const result = await run('Ai-je été remboursé ?', 2, { lang: 'fr' });
  assert.equal(result.code, 'REFUND_ISSUED');
  assert.match(result.reply, /remboursement de 740 MAD/);
});
test('no refund on the first order', async () =>
  assert.equal((await run('Was I refunded?')).code, 'NO_REFUND'));
test('returned parcel cannot be in transit', async () =>
  assert.equal((await run('Where is my order?', 2)).code, 'RETURNED'));
test('unsupported request offers clarification', async () =>
  assert.equal((await run('Can I change the size?')).code, 'CLARIFY'));
test('no arbitrary order objects', async () =>
  await assert.rejects(run('delivery', 0, { order: { ...orders[0], eta: 'tomorrow' } })));
test('order mismatch is blocked before a provider is called', async () => {
  let calls = 0;
  const result = await run('Where is MK-1093?', 0, {
    session: {
      chat() {
        calls++;
      },
    },
  });
  assert.equal(result.ok, false);
  assert.equal(calls, 0);
});
test('SDK guard stops oversized questions', async () => {
  const result = await run('x'.repeat(241));
  assert.match(result.trace.at(-1), /too-long/);
});
test('a correct-looking code without a tool call fails', async () => {
  const result = await run('Delivery date?', 0, { session: provider('NO_DATE') });
  assert.equal(result.ok, false);
});
const lookup = { name: 'check_order', arguments: { topic: 'delivery' } };
for (const text of ['Arriving 14 July', 'ESTIMATE', 'NO_DATE followed by a promise']) {
  test('refuse unsupported answer ' + text, async () => {
    const result = await run('When?', 0, { session: provider(lookup, text) });
    assert.equal(result.ok, false);
    assert.equal(result.trace[1], 'NO_DATE');
    assert.ok(!result.reply.includes(text));
  });
}
test('cannot override the selected order via a tool argument', async () => {
  const result = await run('When?', 0, {
    session: provider(
      { name: 'check_order', arguments: { topic: 'delivery', id: 'MK-1057' } },
      'ESTIMATE',
    ),
  });
  assert.equal(result.ok, false);
});
test('unoffered tools cannot change an order', async () => {
  const result = await run('Issue a refund', 0, {
    session: provider({ name: 'write_refund', arguments: {} }, 'REFUND_ISSUED'),
  });
  assert.equal(result.ok, false);
});
test('valid tool results work with a separate provider implementation', async () => {
  const result = await run('Is it on its way?', 0, { session: provider(lookup, 'NO_DATE') });
  assert.equal(result.code, 'NO_DATE');
});
