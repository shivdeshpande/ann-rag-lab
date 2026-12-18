"""Thin client for a local Ollama server (chat + embeddings)."""
import json

import numpy as np
import requests

from . import config


def chat(prompt: str, model: str, system: str | None = None, schema: dict | None = None,
         temperature: float = 0.0, num_ctx: int = 8192) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    # "/no_think" is qwen3's soft switch; "think": False alone sometimes still
    # leaks a reasoning trace into the content, which we also strip below.
    messages.append({"role": "user", "content": prompt + "\n/no_think"})
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,  # qwen3: skip the reasoning trace, we want short direct outputs
        "options": {"temperature": temperature, "num_ctx": num_ctx, "seed": 7},
    }
    if schema:
        body["format"] = schema
    r = requests.post(f"{config.OLLAMA_URL}/api/chat", json=body, timeout=600)
    r.raise_for_status()
    content = r.json()["message"]["content"]
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1]
    return content.strip()


def chat_json(prompt: str, model: str, schema: dict, system: str | None = None) -> dict:
    return json.loads(chat(prompt, model, system=system, schema=schema))


def embed(texts: list[str], kind: str, batch: int = 32) -> np.ndarray:
    """kind is 'document' or 'query' (nomic-embed-text uses task prefixes)."""
    prefix = "search_document: " if kind == "document" else "search_query: "
    out = []
    for i in range(0, len(texts), batch):
        r = requests.post(
            f"{config.OLLAMA_URL}/api/embed",
            json={"model": config.EMBED_MODEL, "input": [prefix + t for t in texts[i:i + batch]]},
            timeout=600,
        )
        r.raise_for_status()
        out.extend(r.json()["embeddings"])
    v = np.asarray(out, dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)
