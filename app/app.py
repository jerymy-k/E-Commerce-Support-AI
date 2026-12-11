"""E-Commerce Support AI: chat interface for the fine-tuned Qwen2.5-1.5B customer-support model.

Two backends, chosen with environment variables:
- local (default): loads Qwen2.5-1.5B-Instruct + the LoRA adapter with Transformers and merges them.
  ADAPTER_ID is a Hugging Face Hub repo id or a local folder.
- vLLM API: set ESAI_API_URL (e.g. http://localhost:8000/v1) and ESAI_API_KEY to stream from the
  OpenAI-compatible server started by scripts/serve_vllm.sh.

Run locally:  python app/app.py
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import gradio as gr

BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
LOCAL_ADAPTER = Path(__file__).resolve().parents[1] / "outputs" / "lora" / "adapter"
ADAPTER_ID = os.environ.get(
    "ADAPTER_ID", str(LOCAL_ADAPTER) if LOCAL_ADAPTER.exists() else "jerymy-k/qwen2.5-1.5b-ecommerce-support-lora"
)
API_URL = os.environ.get("ESAI_API_URL")
API_KEY = os.environ.get("ESAI_API_KEY", "esai-local-key")
API_MODEL = os.environ.get("ESAI_MODEL_NAME", "esai-support")

# The exact system prompt used during fine-tuning (notebook 01).
SYSTEM_PROMPT = (
    "You are a helpful e-commerce customer support assistant. Provide clear, polite and accurate "
    "guidance about orders, payments, refunds, deliveries and account management. Do not invent "
    "company policies or claim to have performed actions you cannot verify."
)

GITHUB_URL = "https://github.com/jerymy-k/E-Commerce-Support-AI"
LINKEDIN_URL = "https://www.linkedin.com/in/mohamed-elkerymy"
PORTFOLIO_URL = "https://elkerymy.me"

EXAMPLES = {
    "Orders": ["I want to cancel my order {{Order Number}}, how can I do it?",
               "Where can I track my order?"],
    "Refunds & payments": ["How do I get a refund for a damaged item?",
                           "My online payment keeps failing, what should I do?"],
    "Delivery": ["How soon can I expect my delivery?",
                 "How do I change my shipping address?"],
    "Account": ["I forgot my password, how can I recover it?",
                "I want to delete my account."],
}


# --------------------------------------------------------------------------- backends
class LocalBackend:
    """Base model + LoRA adapter merged in memory, generation streamed token by token."""

    def __init__(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if torch.cuda.is_available():
            device, dtype = "cuda", (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        else:
            device, dtype = "cpu", torch.float32
            torch.set_num_threads(os.cpu_count() or 2)
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=dtype)
        self.model = PeftModel.from_pretrained(base, ADAPTER_ID).merge_and_unload().to(device).eval()
        self.lock = threading.Lock()  # one generation at a time on a single device
        self.label = f"Local Transformers · {device.upper()} · adapter `{Path(ADAPTER_ID).name}`"

    def stream(self, messages, max_new_tokens, temperature):
        from transformers import TextIteratorStreamer

        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(**inputs, streamer=streamer, max_new_tokens=int(max_new_tokens),
                      pad_token_id=self.tokenizer.eos_token_id)
        kwargs.update(do_sample=True, temperature=float(temperature), top_p=0.9) if temperature > 0 else \
            kwargs.update(do_sample=False)
        with self.lock:
            thread = threading.Thread(target=self.model.generate, kwargs=kwargs)
            thread.start()
            yield from streamer
            thread.join()


class VLLMBackend:
    """Streams from the OpenAI-compatible vLLM server."""

    def __init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI(base_url=API_URL, api_key=API_KEY)
        self.label = f"vLLM API · `{API_MODEL}`"

    def stream(self, messages, max_new_tokens, temperature):
        response = self.client.chat.completions.create(
            model=API_MODEL, messages=messages, max_tokens=int(max_new_tokens),
            temperature=float(temperature), stream=True,
        )
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


backend = VLLMBackend() if API_URL else LocalBackend()


# --------------------------------------------------------------------------- chat logic
def respond(message: str, history: list[dict], max_new_tokens: float, temperature: float):
    """Stream the assistant's answer, keeping the conversation history."""
    if not message.strip():
        yield "Please type a question."
        return
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-8:]:  # keep the last turns: enough context, bounded prompt size
        content = turn["content"]
        if isinstance(content, list):  # Gradio may store content as a list of parts
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        messages.append({"role": turn["role"], "content": content})
    messages.append({"role": "user", "content": message})

    answer, start = "", time.perf_counter()
    try:
        for piece in backend.stream(messages, max_new_tokens, temperature):
            answer += piece
            yield answer
    except Exception as error:  # show the problem in the chat instead of a blank answer
        yield f"{answer}\n\n⚠️ Generation failed: `{type(error).__name__}: {error}`"
        return
    words = len(answer.split())
    yield f"{answer}\n\n<span class='meta'>{words} words · {time.perf_counter() - start:.1f}s</span>"


# --------------------------------------------------------------------------- interface
THEME = gr.themes.Soft(
    primary_hue="indigo", secondary_hue="violet", neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

CSS = """
.gradio-container {max-width: 1220px !important; margin: auto;}
#hero {padding: 28px 32px; border-radius: 18px; color: white;
       background: linear-gradient(120deg, #312e81 0%, #4f46e5 55%, #7c3aed 100%);}
#hero h1 {color: white; margin: 0 0 6px 0; font-size: 2rem; font-weight: 800; letter-spacing: -0.02em;}
#hero p {color: #e0e7ff; margin: 0; font-size: 1.02rem;}
#hero p b {color: #ffffff;}
.badges {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px;}
.badge {background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
        padding: 5px 12px; border-radius: 999px; font-size: .85rem; color: white;}
.badge b {color: #fde68a;}
.card {border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 14px 16px;
       background: var(--background-fill-primary);}
.card h3 {margin-top: 0;}
.stats td, .stats th {padding: 4px 8px !important; font-size: .86rem;}
.meta {font-size: .78rem; opacity: .6;}
#footer {text-align: center; font-size: .85rem; opacity: .8; margin-top: 8px;}
.example-btn {text-align: left !important; justify-content: flex-start !important; font-size: .86rem !important;}
"""

HERO = f"""
<div id="hero">
  <h1>🛍️ E-Commerce Support AI</h1>
  <p>A customer-support assistant for online stores: orders, payments, refunds, deliveries and accounts.<br>
  <b>Qwen2.5-1.5B-Instruct</b> fine-tuned with <b>LoRA</b> on 26,872 real support conversations (Bitext).</p>
  <div class="badges">
    <span class="badge">BERTScore <b>×2.4</b> vs base model</span>
    <span class="badge">BLEU <b>7.7 → 30.3</b></span>
    <span class="badge"><b>0%</b> invented facts (base: 6%)</span>
    <span class="badge">Human score <b>4.46 / 5</b> (base: 3.32)</span>
    <span class="badge">vLLM serving <b>×104</b> throughput</span>
  </div>
</div>
"""

ABOUT = """
### 📊 Results
<table class="stats">
<tr><th></th><th>Base</th><th>LoRA</th></tr>
<tr><td>BLEU</td><td>7.7</td><td><b>30.3</b></td></tr>
<tr><td>ROUGE-L</td><td>21.1</td><td><b>39.8</b></td></tr>
<tr><td>BERTScore-F1</td><td>20.8</td><td><b>49.3</b></td></tr>
<tr><td>Invented facts</td><td>6%</td><td><b>0%</b></td></tr>
</table>

### ⚙️ How it was built
- **LoRA** r=16 on q/k/v/o projections: 4.4 M trainable parameters (0.28%)
- Loss on the answer only, early stopping on validation loss (best epoch 5/10)
- Compared with **QLoRA** (4-bit NF4): same quality, half the memory, 31% slower
- Served in production with **vLLM** (OpenAI-compatible API)

`{{Placeholders}}` stand for company data (order numbers, phone, URLs) that a real back-end would fill in, so the model never invents them.
"""

with gr.Blocks(title="E-Commerce Support AI", fill_width=False) as demo:
    gr.HTML(HERO)
    with gr.Row(equal_height=False):
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                height=560, show_label=False, layout="bubble",
                placeholder="### 👋 Hi! How can I help with your order today?\nAsk about an order, a refund, a delivery or your account.",
            )
            max_tokens = gr.Slider(64, 512, value=256, step=32, label="Max answer length (tokens)", render=False)
            temperature = gr.Slider(0.0, 1.0, value=0.0, step=0.1, label="Temperature (0 = deterministic)", render=False)
            chat = gr.ChatInterface(
                fn=respond, chatbot=chatbot,
                textbox=gr.Textbox(placeholder="Type your question… e.g. How do I return an item?",
                                   show_label=False, submit_btn=True, stop_btn=True, elem_id="msg", render=False),
                additional_inputs=[max_tokens, temperature],
                additional_inputs_accordion="⚙️ Generation settings",
                concurrency_limit=1, fill_height=False,
            )
        with gr.Column(scale=2, min_width=300):
            with gr.Column(elem_classes="card"):
                gr.Markdown("### 💬 Try a request")
                for category, questions in EXAMPLES.items():
                    gr.Markdown(f"**{category}**")
                    for q in questions:
                        btn = gr.Button(q, size="sm", variant="secondary", elem_classes="example-btn")
                        btn.click(fn=lambda q=q: q, inputs=None, outputs=chat.textbox)
            with gr.Column(elem_classes="card"):
                gr.Markdown(ABOUT)
            gr.Markdown(f"<span class='meta'>Backend: {backend.label}</span>")
    gr.HTML(
        f"<div id='footer'>Built by <b>Mohamed Elkerymy</b> · "
        f"<a href='{GITHUB_URL}' target='_blank'>Source code</a> · "
        f"<a href='{LINKEDIN_URL}' target='_blank'>LinkedIn</a> · "
        f"<a href='{PORTFOLIO_URL}' target='_blank'>Portfolio</a></div>"
    )

if __name__ == "__main__":
    # Host and port come from GRADIO_SERVER_NAME / GRADIO_SERVER_PORT (set automatically on Spaces).
    demo.queue().launch(theme=THEME, css=CSS)
