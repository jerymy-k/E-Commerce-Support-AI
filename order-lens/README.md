# OrderLens

**Can a shopper get a delivery promise just by suggesting a date?** Select the first sample order and ask “Will it arrive tomorrow?” The carrier has no estimate. The reply can explain the missing information, but it cannot confirm tomorrow.

This browser demo explores a question from [my Qwen customer-support project](https://github.com/jerymy-k/E-Commerce-Support-AI). How can a support assistant use order facts without inventing dates or refund amounts? The two projects take different approaches. OrderLens uses [TensorPass AI Connect](https://github.com/tensorpass/aiconnect) and a read-only lookup. It does not run Qwen or require a GPU.

![OrderLens showing the missing delivery date case](OrderLens-preview.png)

## Try it

**No install needed.** Open [OrderLens.html](./OrderLens.html), click **Download raw file**, then open the saved file locally. Select a different order to see the reply change.

### Run the source

From the repository root of this branch, enter the demo directory with `cd order-lens`.

Use Node.js 24 and npm from this directory.

```sh
npm ci
npm test
npm start
```

Open [localhost](http://127.0.0.1:4173). To make a portable offline page, run `npm run build` and open `dist/OrderLens.html` directly in a browser. It contains the SDK and inline illustrations.

| Select | Ask | Look for |
| --- | --- | --- |
| MK-1042 | Will it arrive tomorrow? | NO_DATE. No delivery promise. |
| MK-1057 | When is my parcel arriving? | ESTIMATE. A date with a caveat. |
| MK-1093, FR | Ai-je été remboursé ? | REFUND_ISSUED. The 740 MAD amount appears without a bank processing date. |
| MK-1042 | Where is MK-1093? | Order mismatch before any provider call. |

Each question is independent. The EN and FR buttons change the reply language and restart the sample. The check panel shows the latest tool result or why the lookup stopped.

## What runs

- **Offline** uses AI Connect's real `runConversation`, `createChatGuard` and `finalAnswer`. A deterministic JavaScript provider stands in for an AI model. Its keyword matching is intentionally small and can misunderstand phrasing. It is not an AI quality benchmark.
- **AI Wallet** uses a connected provider session. On localhost or HTTPS, install [AI Wallet](https://tensorpass.app), connect a provider, choose **Offline demo → AI Wallet**, enter a [public site key](https://plan.tensorpass.app/sites) and connect. Ask a new question to initiate a request. The key belongs in the site-key field only. Never enter a provider secret. Live questions and tool results go to the connected provider and may consume plan usage. Free answers are disabled. Use only fictional examples.

## Why a wrong date doesn't get through

1. The provider classifies a question as delivery, refund or help. The SDK permits a single read-only tool call. The application binds that call to the selected sample.
2. The tool returns a short code. Order details stay in the app unless the user types them in a question.
3. The final answer must exactly match that code in the same turn. A plausible response without evidence, a changed code or extra model prose gets withheld.
4. English or French templates render the facts. The provider can still choose the wrong topic. This check controls factual values, not intent classification.

All three records are fictional and visible to anyone with the page. Real commerce data would require server-side authorization and authenticated lookups. The tests exercise the SDK with controlled providers, including fabricated dates, unauthorized tool arguments, unsupported actions and missing evidence. They do not test an authenticated wallet or a real model.

## Source map

- `src/support.mjs` implements the lookup, SDK loop and answer checks.
- `src/page.mjs` handles order switching, language and wallet state.
- `tests/support.test.mjs` covers the intended behavior and failure cases.
- `build.mjs` bundles the page and third-party notices. `serve.mjs` serves only the built document on loopback.

Built by Mohamed Elkerymy.
