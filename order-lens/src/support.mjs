import { createChatGuard, finalAnswer, GuardStop, runConversation } from '@tensorpass/aiconnect';

// Entirely fictional. Production order access would require a session and server-side
// authorization. The model never supplies the order id, dates, or amount.
export const orders = [
  {
    id: 'MK-1042',
    product: 'Atlas daypack',
    color: 'Cobalt',
    price: 480,
    state: 'In transit',
    city: 'Agadir',
    eta: null,
    refund: null,
  },
  {
    id: 'MK-1057',
    product: 'Medina tote',
    color: 'Saffron',
    price: 260,
    state: 'In transit',
    city: 'Safi',
    eta: '30 Dec 2026',
    refund: null,
  },
  {
    id: 'MK-1093',
    product: 'Rif weekender',
    color: 'Olive',
    price: 740,
    state: 'Returned',
    city: 'Casablanca',
    eta: null,
    refund: 740,
  },
];

export function facts(order) {
  const returned = order.state === 'Returned';
  return {
    delivery: returned ? 'RETURNED' : order.eta ? 'ESTIMATE' : 'NO_DATE',
    refund: order.refund != null ? 'REFUND_ISSUED' : 'NO_REFUND',
    help: 'CLARIFY',
  };
}

const replies = {
  NO_DATE: (o) => [
    'Your ' +
      o.product +
      ' is on its way to ' +
      o.city +
      '. The carrier hasn’t provided a delivery date yet. Check tracking again after the next scan.',
    'Votre commande est en route vers ' +
      o.city +
      '. Le transporteur n’a pas encore communiqué de date de livraison. Consultez le suivi après le prochain scan.',
  ],
  ESTIMATE: (o) => [
    'Your ' +
      o.product +
      ' is on its way to ' +
      o.city +
      '. The carrier estimates delivery on ' +
      o.eta +
      '. That date may change.',
    'Votre commande est en route vers ' +
      o.city +
      '. La livraison est prévue le ' +
      o.eta +
      '. Cette date peut encore changer.',
  ],
  RETURNED: () => [
    'The parcel has been returned. There’s no delivery scheduled.',
    'Le colis a été retourné. Aucune livraison n’est prévue.',
  ],
  REFUND_ISSUED: (o) => [
    'A refund of ' +
      o.refund +
      ' MAD was issued. Your bank hasn’t confirmed when it will appear in your account.',
    'Un remboursement de ' +
      o.refund +
      ' MAD a été émis. La date de réception sur votre compte reste à confirmer auprès de votre banque.',
  ],
  NO_REFUND: () => [
    'I can’t see a refund on this order. If you already requested one, please contact the store with your order number.',
    'Aucun remboursement ne figure sur cette commande. Si vous en avez déjà demandé un, contactez la boutique avec votre numéro de commande.',
  ],
  CLARIFY: () => [
    'I can check delivery dates or refunds for the selected order. Which would you like to check?',
    'Je peux vérifier la livraison ou le remboursement de la commande sélectionnée. Que souhaitez-vous vérifier ?',
  ],
};

export function renderReply(code, order, lang) {
  return replies[code](order)[lang === 'fr' ? 1 : 0];
}

// This test double stands in only for the provider. Guards, the tool loop,
// tool results and step limits all run through the real AI Connect SDK.
export function fixtureSession(question) {
  const q = question
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
  const refund = /refund|rembours|money back|argent/.test(q);
  const shipping =
    /arriv|eta\b|when|delivery|deliver|track|parcel|ship|where|order|livr|colis|quand|suivi|commande/.test(
      q,
    );
  const topic = refund ? 'refund' : shipping ? 'delivery' : 'help';
  return {
    providerId: 'fixture',
    model: 'rules-v1',
    async chat({ messages }) {
      const last = messages.at(-1);
      if (last.role !== 'tool') {
        return {
          model: this.model,
          finishReason: 'toolCalls',
          message: {
            role: 'assistant',
            content: '',
            toolCalls: [{ id: 'fixture-1', name: 'check_order', arguments: { topic } }],
          },
        };
      }
      const key = /"code"\s*:\s*"([A-Z_]+)"/.exec(last.content)?.[1];
      return {
        model: this.model,
        finishReason: 'stop',
        message: { role: 'assistant', content: key ?? 'INVALID' },
      };
    },
  };
}

export async function resolveQuestion({ order, question, lang = 'en', session, signal }) {
  const trace = [];
  let verified = null;
  const rejected = (message, reason) => ({ ok: false, reply: message, trace: [...trace, reason] });
  const fr = lang === 'fr';
  if (!orders.includes(order)) throw new TypeError('Choose a sample order.');
  const q = question.trim();
  if ([...q.matchAll(/\bMK[- ]?\d+\b/gi)].some((m) => m[0].toUpperCase() !== order.id)) {
    return rejected(
      fr
        ? 'Sélectionnez la bonne commande avant de continuer.'
        : 'Please select that order before asking about it.',
      'Order mismatch',
    );
  }
  const tools = {
    async listTools() {
      return [
        {
          name: 'check_order',
          description: 'Check one topic on the selected order. Use help for unsupported questions.',
          annotations: { readOnlyHint: true },
          inputSchema: {
            type: 'object',
            additionalProperties: false,
            properties: { topic: { type: 'string', enum: ['delivery', 'refund', 'help'] } },
            required: ['topic'],
          },
        },
      ];
    },
    async callTool(name, args) {
      if (
        name !== 'check_order' ||
        Object.keys(args).length !== 1 ||
        !['delivery', 'refund', 'help'].includes(args.topic)
      ) {
        throw new Error('Unexpected tool input');
      }
      verified = facts(order)[args.topic];
      trace.push('check_order · ' + args.topic, verified);
      return JSON.stringify({ code: verified });
    },
  };
  const messages = [
    {
      role: 'system',
      content:
        'Classify one shopping support question in English or French. Call check_order once. Choose refund for refund status, delivery for tracking or ETA, help for anything else. After the call, return ONLY the exact code field as plain text, without JSON, punctuation or explanation. Never supply other data.',
    },
    { role: 'user', content: q },
  ];
  try {
    const result = await runConversation({
      messages,
      tools,
      session: session ?? fixtureSession(q),
      signal,
      maxSteps: 2,
      maxToolCalls: 1,
      guard: createChatGuard({
        scope: 'Order delivery and refund status',
        maxInputLength: 240,
        visibleTools: ['check_order'],
        allowedLinkHosts: [],
      }),
    });
    const answer = finalAnswer(result)?.content?.trim();
    // Never put free-form model text in the customer-facing answer.
    if (verified && answer === verified) {
      return {
        ok: true,
        code: verified,
        reply: renderReply(verified, order, lang),
        trace: [...trace, 'Verified'],
      };
    }
    return rejected(
      fr
        ? 'Réponse non vérifiée. Reformulez votre question.'
        : 'I couldn’t verify that answer. Try asking again.',
      'No matching tool result',
    );
  } catch (error) {
    if (error instanceof GuardStop) {
      return rejected(
        fr
          ? 'Posez une courte question sur la livraison ou le remboursement.'
          : 'Please ask a short question about delivery or refunds.',
        'SDK guard · ' + error.reason,
      );
    }
    if (signal?.aborted) throw error;
    return rejected(
      fr
        ? 'Service indisponible. Réessayez ou utilisez le mode démo.'
        : 'The session could not answer. Retry or use the offline demo.',
      'Session stopped',
    );
  }
}
