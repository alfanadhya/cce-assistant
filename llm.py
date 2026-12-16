"""Model backends, switched by CCE_MODE.

local : Ollama (Qwen3) for text, bge-m3 for embeddings           -> PC with GPU, the design in CLAUDE.md
cloud : Gemini API for text, gemini-embedding-001 for embeddings -> Streamlit Community Cloud (no torch)
Heavy libraries are imported only inside the backend that needs them.
"""
import time

import numpy as np
import requests

from docs_config import (CLOUD, EMBED_MODEL, GEMINI_API_KEY, GEMINI_EMBED_DIM, GEMINI_EMBED_MODEL,
                         GEMINI_MODEL, OLLAMA_URL)

_st_model = None
_gemini = None


def gemini():
    global _gemini
    if _gemini is None:
        from google import genai
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY missing: put it in .streamlit/secrets.toml or the environment")
        _gemini = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini


def _retry(fn, tries=4):
    """Free-tier quotas answer 429 sometimes: wait and try again."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:                       # noqa: BLE001 - SDK raises several error types
            if i == tries - 1 or "429" not in str(e) and "RESOURCE_EXHAUSTED" not in str(e):
                raise
            time.sleep(10 * (i + 1))


# ---------------------------------------------------------------- text generation

def chat(user, system=None, local_model=None, max_ctx=8192):
    """One-turn chat at temperature 0. local_model = Ollama model name (ignored in cloud mode)."""
    if CLOUD:
        from google.genai import types
        cfg = types.GenerateContentConfig(system_instruction=system, temperature=0)
        resp = _retry(lambda: gemini().models.generate_content(model=GEMINI_MODEL, contents=user, config=cfg))
        return (resp.text or "").strip()

    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    resp = requests.post(OLLAMA_URL, timeout=300, json={
        "model": local_model, "messages": messages, "think": False, "stream": False,
        "options": {"temperature": 0, "num_ctx": max_ctx},
    })
    resp.raise_for_status()
    return resp.json()["message"]["content"].split("</think>")[-1].strip()   # drop reasoning if any


# ---------------------------------------------------------------- embeddings

def embed(texts, kind="query"):
    """Return L2-normalised vectors (n, dim). kind = "query" or "document"."""
    if CLOUD:
        from google.genai import types
        cfg = types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT",
            output_dimensionality=GEMINI_EMBED_DIM)
        vecs = []
        for i in range(0, len(texts), 20):          # small batches for the free tier
            batch = texts[i:i + 20]
            resp = _retry(lambda: gemini().models.embed_content(model=GEMINI_EMBED_MODEL, contents=batch, config=cfg))
            vecs += [e.values for e in resp.embeddings]
        v = np.array(vecs, dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)   # truncated Gemini vectors need normalising

    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer
        _st_model = SentenceTransformer(EMBED_MODEL)
    return _st_model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=len(texts) > 20)
