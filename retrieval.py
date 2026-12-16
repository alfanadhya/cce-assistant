"""Phase 2 - hybrid search for one question.

search(question, model):
  1. translate the Indonesian question to English (Qwen3 via Ollama), codes kept as-is
  2. filter: asset_model in {model, "general"}   (TCW 2000 and TCW 3000 never mix)
  3. four ranked lists: dense (bge-m3) + BM25, each for the ID and the EN query
  4. merge them with RRF (Reciprocal Rank Fusion)
  5. rerank the candidates with bge-reranker-v2-m3, each chunk with the query in ITS language
     (cloud mode: no reranker - RRF order is kept and the best dense cosine is the score for gate A)
  6. return the top 5 with printed_page (to cite) and pdf_page
"""
import re
from functools import lru_cache

from qdrant_client import models
from rank_bm25 import BM25Okapi

from docs_config import CLOUD, COLLECTION, DOCS, DOCS_BY_ID, RERANK_MODEL, TRANSLATE_MODEL
from llm import chat, embed
from step3_index import get_client

MODELS = sorted({d["asset_model"] for d in DOCS} - {"general"})   # e.g. ["tcw2000", "tcw3000"]
N_PER_LIST = 20     # hits taken from each of the 4 lists
N_CANDIDATES = 20   # RRF candidates sent to the reranker
RRF_K = 60
TOP_K = 5

# ---------------------------------------------------------------- 1. translation

# Things that must survive translation unchanged: model names, error codes, temperatures.
CODE_PATTERNS = [
    r"\b[A-Z]{2,4}[- ]?\d{2,4}(?:[- ]?[A-Z]{1,2})?\b",   # TCW 2000 AC, HBC-80, HTC-40
    r"\b[A-Z]\d{1,2}\b",                                  # F1, E2, H1
    r"[+-]?\d+(?:[.,]\d+)?\s?°\s?C",                      # +8 °C, -20°C
]

TRANSLATE_PROMPT = """Translate this question from Indonesian to English.
Rules:
- Keep model names, error codes, part numbers and numbers EXACTLY as written (e.g. TCW 2000 AC, F1, HBC-80, +8 °C).
- Use these cold-chain terms: kulkas / lemari es = refrigerator; freezer = freezer; bunga es = frost;
  cool pack / kotak dingin = cool water pack; uji kocok = shake test; termos vaksin / vaccine carrier = vaccine carrier;
  cold box = cold box; dicairkan / defrost = defrost; kotak es (icepack) = icepack; mati listrik = power failure.
- Output only the English question, nothing else.

Question: {q}"""


def find_codes(text):
    codes = []
    for pat in CODE_PATTERNS:
        codes += [m.group(0).strip() for m in re.finditer(pat, text)]
    return list(dict.fromkeys(codes))


def _norm(s):
    return re.sub(r"[\s\-°]", "", s).lower()


def translate(question):
    english = chat(TRANSLATE_PROMPT.format(q=question), local_model=TRANSLATE_MODEL, max_ctx=2048).strip('"')
    english = english.splitlines()[0].strip() if english else question
    # Guard: if the LLM changed or dropped a code, append the original code.
    missing = [c for c in find_codes(question) if _norm(c) not in _norm(english)]
    if missing:
        english += " " + " ".join(missing)
    return english


# ---------------------------------------------------------------- 2. filter

def model_filter(model):
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose one of {MODELS}")
    return models.Filter(must=[models.FieldCondition(
        key="asset_model", match=models.MatchAny(any=[model, "general"]))])


def chunk_key(payload):
    return f"{payload['doc_id']}#{payload['chunk_no']}"


# ---------------------------------------------------------------- 3a. dense

def dense_search(client, query, flt, cosines=None):
    """cosines (dict) collects the best cosine per chunk: the gate score in cloud mode."""
    vec = embed([query], kind="query")[0].tolist()
    hits = client.query_points(COLLECTION, query=vec, query_filter=flt,
                               limit=N_PER_LIST, with_payload=True).points
    if cosines is not None:
        for h in hits:
            key = chunk_key(h.payload)
            cosines[key] = max(cosines.get(key, 0.0), h.score)
    return [h.payload for h in hits]


# ---------------------------------------------------------------- 3b. BM25

def tokenize(text):
    # keeps codes together: "hbc-80", "f1", "2.3"
    return re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())


_bm25_cache = {}


def bm25_index(client, model):
    """BM25 over the same filtered chunks (built once per model, from Qdrant payloads).
    Takes the open client: local Qdrant allows only one client at a time."""
    if model in _bm25_cache:
        return _bm25_cache[model]
    payloads, offset = [], None
    while True:
        points, offset = client.scroll(COLLECTION, scroll_filter=model_filter(model), limit=256,
                                       offset=offset, with_payload=True)
        payloads += [p.payload for p in points]
        if offset is None:
            break
    _bm25_cache[model] = BM25Okapi([tokenize(p["section"] + " " + p["text"]) for p in payloads]), payloads
    return _bm25_cache[model]


def bm25_search(client, model, query):
    bm25, payloads = bm25_index(client, model)
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return [payloads[i] for i in order[:N_PER_LIST] if scores[i] > 0]


# ---------------------------------------------------------------- 4. RRF

def rrf(ranked_lists):
    """score(chunk) = sum over lists of 1 / (k + rank). Rank starts at 1."""
    scores, payloads, ranks = {}, {}, {}
    for name, lst in ranked_lists.items():
        for rank, p in enumerate(lst, start=1):
            key = chunk_key(p)
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
            payloads[key] = p
            ranks.setdefault(key, {})[name] = rank
    order = sorted(scores, key=lambda k: -scores[k])
    return [(payloads[k], scores[k], ranks[k]) for k in order]


# ---------------------------------------------------------------- 5. rerank

@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder      # local mode only (needs torch)
    return CrossEncoder(RERANK_MODEL, max_length=1024)


def rerank(candidates, q_id, q_en, cosines=None):
    if CLOUD:   # no cross-encoder: keep the RRF order, score = best dense cosine
        return [(c, cosines.get(chunk_key(c[0]), 0.0)) for c in candidates]
    pairs = []
    for p, _, _ in candidates:
        lang = DOCS_BY_ID[p["doc_id"]].get("lang", "en")
        pairs.append((q_en if lang == "en" else q_id, p["text"]))
    scores = get_reranker().predict(pairs, batch_size=8)
    return sorted(zip(candidates, scores), key=lambda x: -x[1])


# ---------------------------------------------------------------- search

def search(question, model, top_k=TOP_K, client=None):
    """Return {"question", "question_en", "model", "results": [top_k dicts]}."""
    flt = model_filter(model)
    q_en = translate(question)
    own_client = client is None
    client = client or get_client()
    try:
        cosines = {}
        lists = {
            "dense_id": dense_search(client, question, flt, cosines),
            "dense_en": dense_search(client, q_en, flt, cosines),
            "bm25_id": bm25_search(client, model, question),
            "bm25_en": bm25_search(client, model, q_en),
        }
    finally:
        if own_client:
            client.close()
    candidates = rrf(lists)[:N_CANDIDATES]
    ranked = rerank(candidates, question, q_en, cosines)[:top_k]

    results = []
    for rank, ((p, rrf_score, list_ranks), score) in enumerate(ranked, start=1):
        assert p["asset_model"] in (model, "general")      # the filter must hold
        results.append({
            "rank": rank,
            "rerank_score": round(float(score), 4),
            "rrf_score": round(rrf_score, 4),
            "list_ranks": list_ranks,           # where it came from, e.g. {"dense_en": 1, "bm25_en": 3}
            "doc_id": p["doc_id"],
            "title": p["title"],
            "asset_model": p["asset_model"],
            "section": p["section"],
            "chunk_type": p["chunk_type"],
            "printed_page": p["printed_page"],  # cite this one
            "pdf_page": p["pdf_page"],
            "text": p["text"],
        })
    return {"question": question, "question_en": q_en, "model": model, "results": results}
