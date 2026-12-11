"""Client for the chatbot served by vLLM through its OpenAI-compatible API.

Interactive chat in a terminal (server running on port 8000):
    PYTHONPATH=src python -m e_commerce_support_ai.client
"""

from __future__ import annotations

import os
import time

from openai import OpenAI

from .config import DATASET_PATH

BASE_URL = os.environ.get("ESAI_API_URL", "http://localhost:8000/v1")
API_KEY = os.environ.get("ESAI_API_KEY", "esai-local-key")
MODEL_NAME = os.environ.get("ESAI_MODEL_NAME", "esai-support")


def system_prompt() -> str:
    """The exact system prompt used for training (saved by notebook 01)."""
    import json

    metadata = DATASET_PATH.parent / "preprocessing_metadata.json"
    return json.loads(metadata.read_text(encoding="utf-8"))["system_prompt"]


class SupportChatbot:
    """Keeps the conversation history and sends it to the vLLM server."""

    def __init__(self, base_url: str = BASE_URL, api_key: str = API_KEY, model: str = MODEL_NAME,
                 system: str | None = None, max_tokens: int = 256):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model, self.max_tokens = model, max_tokens
        self.messages = [{"role": "system", "content": system or system_prompt()}]

    def ask(self, question: str, stream: bool = False) -> str:
        self.messages.append({"role": "user", "content": question})
        response = self.client.chat.completions.create(
            model=self.model, messages=self.messages, max_tokens=self.max_tokens,
            temperature=0.0, stream=stream,
        )
        if stream:
            parts = []
            for chunk in response:
                delta = chunk.choices[0].delta.content or "" if chunk.choices else ""
                print(delta, end="", flush=True)
                parts.append(delta)
            print()
            answer = "".join(parts)
        else:
            answer = response.choices[0].message.content
        self.messages.append({"role": "assistant", "content": answer})
        return answer


def main() -> None:
    bot = SupportChatbot()
    print(f"Connected to {BASE_URL} ({bot.model}). Type 'quit' to exit.\n")
    while (question := input("Customer: ").strip()).lower() not in {"quit", "exit"}:
        start = time.perf_counter()
        print("Assistant: ", end="")
        bot.ask(question, stream=True)
        print(f"[{time.perf_counter() - start:.2f}s]\n")


if __name__ == "__main__":
    main()
