import { AiConnect } from '@tensorpass/aiconnect';
import { orders, resolveQuestion } from './support.mjs';
import { drawBag } from './bags.mjs';

const $ = (id) => document.getElementById(id);
let index = 0,
  lang = 'en',
  live = false,
  client,
  pending,
  connectAttempt = 0;
const samples = {
  en: ['Will it arrive tomorrow?', 'Was I refunded?', 'Can I change the size?'],
  fr: ['Livraison demain ?', 'Ai-je été remboursé ?', 'Puis-je changer de taille ?'],
};
const explanation = {
  NO_DATE:
    'There’s no carrier estimate on file. Even if the question suggests a date, the reply cannot promise one.',
  ESTIMATE: 'An estimate is available. The wording keeps it separate from a guarantee.',
  RETURNED: 'The order was returned, so the reply skips the delivery estimate.',
  REFUND_ISSUED: 'The refund amount comes from this order. A bank processing date is not on file.',
  NO_REFUND: 'There is no refund record. No amount or transfer date can be confirmed.',
  CLARIFY: 'Only delivery and refund lookups are supported. No change was made.',
};
function element(type, text, cls = '') {
  const node = document.createElement(type);
  node.className = cls;
  node.textContent = text;
  return node;
}
function write(text, cls) {
  $('chat').append(element('div', text, cls));
  $('chat').scrollTop = $('chat').scrollHeight;
}
function busy(value) {
  $('send').disabled = value;
  $('chat').setAttribute('aria-busy', String(value));
}
function showEvidence({ ok, trace, code }) {
  $('trace').replaceChildren();
  trace.forEach((part, i) => {
    if (i) $('trace').append(' → ');
    $('trace').append(element('span', part, i === trace.length - 1 ? (ok ? 'ok' : 'stop') : ''));
  });
  $('why').textContent =
    explanation[code] ??
    'No unverified model response was shown. This lookup cannot modify an order.';
}
async function ask(raw) {
  const question = raw.trim();
  if (!question) return;
  if (pending) return;
  const ctrl = new AbortController();
  pending = ctrl;
  const timer = setTimeout(() => ctrl.abort(), 30000);
  const order = orders[index];
  $('question').value = '';
  write(question, 'text customer');
  busy(true);
  $('trace').textContent = 'Checking the selected order…';
  $('why').textContent = '';
  let result;
  try {
    const session = live ? client.state.session : undefined;
    if (live && !session) throw new Error('Disconnected');
    result = await resolveQuestion({ order, question, lang, session, signal: ctrl.signal });
  } catch {
    result = {
      ok: false,
      trace: ['No response'],
      reply: 'No answer received. Check your wallet or switch to the offline demo.',
    };
  } finally {
    clearTimeout(timer);
  }
  if (pending !== ctrl) return;
  pending = null;
  busy(false);
  write((live ? 'AI Wallet' : 'Offline demo') + '  ·  ' + order.id, 'by');
  write(result.reply, 'text agent');
  showEvidence(result);
}
function reset() {
  pending?.abort();
  pending = null;
  busy(false);
  $('question').value = '';
  $('chat').replaceChildren();
  $('trace').textContent = 'Waiting for a question';
  $('why').textContent = '';
  const order = orders[index];
  $('pos').textContent = '0' + (index + 1) + ' / 03';
  for (const field of ['product', 'city', 'state', 'color']) $(field).textContent = order[field];
  $('price').textContent = order.price + ' MAD';
  $('eta').textContent = order.eta ?? (order.state === 'Returned' ? 'N/A' : 'Not available');
  $('refund').textContent = order.refund != null ? order.refund + ' MAD' : 'None';
  drawBag(index);
  for (const id of ['en', 'fr']) $(id).setAttribute('aria-pressed', String(lang === id));
  $('samples').replaceChildren(
    ...samples[lang].map((text) => {
      const button = element('button', text);
      button.onclick = () => ask(text);
      return button;
    }),
  );
  $('question').placeholder =
    lang === 'en' ? 'Ask about delivery or refunds…' : 'Livraison ou remboursement…';
  if (!live) ask(samples[lang][index === 2 ? 1 : 0]);
  else
    write(
      lang === 'en'
        ? 'Ask a question to run a live lookup.'
        : 'Posez une question pour lancer une recherche.',
      'text agent',
    );
}
$('ask').onsubmit = (event) => {
  event.preventDefault();
  ask($('question').value);
};
$('reset').onclick = reset;
for (const id of ['en', 'fr'])
  $(id).onclick = () => {
    lang = id;
    reset();
  };
orders.forEach((o, i) => $('choose').add(new Option(o.id + '  ·  ' + o.product, i)));
$('choose').onchange = () => {
  index = Number($('choose').value);
  reset();
};

const dialog = $('settings');
$('mode').onclick = () => dialog.showModal();
$('close').onclick = () => dialog.close();
dialog.onclose = () => {
  connectAttempt++;
  $('connect').disabled = false;
  $('feedback').textContent = '';
};
function switchMode(next) {
  live = next;
  $('modeLabel').textContent = live ? 'AI Wallet' : 'Offline demo';
  $('mode').classList.toggle('live', live);
  $('explain').textContent = live
    ? 'Questions go to your connected AI provider. Use fictional data.'
    : 'Demo uses local rules. No AI account or network needed.';
  dialog.close();
  reset();
}
$('offline').onclick = () => {
  switchMode(false);
  client = undefined;
  $('key').value = '';
};
$('connect').onclick = async () => {
  const key = $('key').value.trim();
  const report = (msg) => {
    $('feedback').textContent = msg;
  };
  if (!/^tpk_[a-zA-Z0-9_-]+$/.test(key))
    return report('Enter a public TensorPass site key beginning with tpk_.');
  if (location.protocol !== 'https:' && !['localhost', '127.0.0.1'].includes(location.hostname))
    return report('Open this demo on localhost or HTTPS to use AI Wallet.');
  const attempt = ++connectAttempt;
  $('connect').disabled = true;
  report('Checking AI Wallet…');
  try {
    const next = new AiConnect({ siteKey: key, freeAnswers: false });
    const state = await next.settledState(AbortSignal.timeout(10000));
    if (attempt !== connectAttempt) return;
    if (state.status === 'disconnected') await next.connect();
    const ready = await next.settledState(AbortSignal.timeout(15000));
    if (attempt !== connectAttempt) return;
    if (ready.status !== 'connected')
      return report('No connected wallet found. Check AI Wallet and try again.');
    client = next;
    switchMode(true);
  } catch {
    if (attempt === connectAttempt)
      report('Connection unavailable. Check the extension or use the offline demo.');
  } finally {
    if (attempt === connectAttempt) $('connect').disabled = false;
  }
};
reset();
