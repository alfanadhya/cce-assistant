"""Phase 1 - document registry.

One entry per PDF. "Keep English pages only" is decided here, by page range,
not by language detection (page ranges were checked by hand, 2026-12-16).

page_ranges : inclusive PDF page ranges (1-based, as the PDF viewer shows them)
page_offset : printed_page = pdf_page - page_offset
"""
import os
from pathlib import Path

ROOT = Path(__file__).parent


def _secret(name, default=None):
    """Environment first (Streamlit Cloud exposes root-level secrets as env vars),
    then .streamlit/secrets.toml (so plain scripts work locally too)."""
    if os.getenv(name):
        return os.getenv(name)
    try:                                   # Streamlit Cloud: secrets live outside the repo -> st.secrets
        import streamlit as st
        if name in st.secrets:
            return st.secrets[name]
    except Exception:                      # noqa: BLE001 - no streamlit / no secrets file
        pass
    path = ROOT / ".streamlit" / "secrets.toml"
    if path.exists():
        import tomllib
        return tomllib.loads(path.read_text(encoding="utf-8")).get(name, default)
    return default


# "local" = Ollama + bge-m3 + reranker (PC);  "cloud" = Gemini API, no torch (Streamlit Community Cloud)
# Environment only (not secrets.toml), so a local secrets file can never switch the PC app to cloud.
# Streamlit Cloud exposes root-level secrets as environment variables, so CCE_MODE set there works.
MODE = os.getenv("CCE_MODE", "cloud")
CLOUD = MODE == "cloud"

CORPUS = ROOT / "corpus"
PARSED_DIR = ROOT / "parsed"        # Docling JSON cache
CHUNKS_DIR = ROOT / "chunks"        # chunk JSONL (shared by both modes)
QDRANT_PATH = ROOT / ("qdrant_cloud" if CLOUD else "qdrant_data")   # each mode has its own vectors
MANIFEST = ROOT / "manifest.json"   # file hash per doc

COLLECTION = "cce_chunks_gemini" if CLOUD else "cce_chunks"
EMBED_MODEL = "BAAI/bge-m3"
MAX_TOKENS = 800                    # split a chunk only above this (bge-m3 tokens)
CHUNKER_VERSION = "1"               # bump when chunking logic changes -> re-index all

# Phase 2 - search
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
OLLAMA_URL = "http://localhost:11434/api/chat"
# Non-thinking Qwen3 4B (2026-12-16): ~0.2 s per translation, better than qwen2.5:3b on
# untrained terms (engsel = hinge, VVM). Plain qwen3:4b always "thinks" (~37 s) - don't use it.
TRANSLATE_MODEL = os.getenv("CCE_TRANSLATE_MODEL", "qwen3:4b-instruct-2507-q4_K_M")

# Phase 3 - answer
# qwen3:8b (2026-12-16): 8/8 like 4b-instruct, clearer Indonesian and more complete steps.
ANSWER_MODEL = os.getenv("CCE_ANSWER_MODEL", "qwen3:8b")
RERANK_MIN = 0.30      # gate A: best rerank score below this -> refuse without calling the LLM
REFUSAL = "Tidak ditemukan di manual, hubungi teknisi"

# Cloud mode (Gemini)
GEMINI_API_KEY = _secret("GEMINI_API_KEY")
# gemini-2.5-flash is closed to new keys (2026-12-16); 3.5-flash-lite ~4 s vs 3.5-flash ~23 s per call
GEMINI_MODEL = _secret("CCE_GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBED_MODEL = "gemini-embedding-001"
GEMINI_EMBED_DIM = 768
COSINE_MIN = 0.55      # cloud gate A (no reranker): best dense cosine below this -> refuse. Tuned by check_answer.py
GATE_MIN = COSINE_MIN if CLOUD else RERANK_MIN
EMBED_DIM = GEMINI_EMBED_DIM if CLOUD else 1024

DOCS = [
    {
        "doc_id": "tcw2000_manual",
        "file": "820.9506.87 USER MANUAL TCW 2000 AC EN ES FR PT IT DE  ED0326.pdf",
        "asset_model": "tcw2000",
        "doc_type": "manual",
        "title": "TCW 2000 AC User Manual",
        # 6-19 = English chapters (3-5 are language list + TOC)
        # 100-111 = technical data, spare parts, wiring (multilingual tables, English rows)
        "page_ranges": [(6, 19), (100, 111)],
        "annex_ranges": [(100, 111)],   # drop multilingual captions here
        "lang": "en",                   # chunk language -> which query the reranker uses
        "cite": "Manual TCW 2000 AC",   # short name used in answer citations
        "page_offset": 0,
        "default_section": "TCW 2000 AC",
    },
    {
        "doc_id": "tcw3000_manual",
        "file": "pdf-tcw-3000-ac-vaccine-refrigerator-manual_compress.pdf",
        "asset_model": "tcw3000",
        "doc_type": "manual",
        "title": "TCW 3000 AC User Manual",
        # 6-20 = English chapters; 102-110 = technical data, spare parts, wiring
        "page_ranges": [(6, 20), (102, 110)],
        "annex_ranges": [(102, 110)],
        "lang": "en",                   # chunk language -> which query the reranker uses
        "cite": "Manual TCW 3000 AC",   # short name used in answer citations
        "page_offset": 0,
        "default_section": "TCW 3000 AC",
    },
    {
        "doc_id": "who_iip_module2",
        "file": "WHO_Immunization in practice a practical guide for health staff.pdf",
        "asset_model": "general",
        "doc_type": "guidebook",
        "title": "WHO Immunization in Practice - Module 2: The vaccine cold chain",
        # Module 2 only: pdf 116-176 = printed 99-159
        "page_ranges": [(116, 176)],
        "annex_ranges": [],
        "lang": "en",                   # chunk language -> which query the reranker uses
        "cite": "WHO Immunization in Practice, Modul 2",   # short name used in answer citations
        "page_offset": 17,
        "default_section": "Module 2. The vaccine cold chain",
        "not_a_heading": r"MODULE \d",   # running page banner, not a section
    },
]

DOCS_BY_ID = {d["doc_id"]: d for d in DOCS}


if __name__ == "__main__":
    # Check: every file exists and every page range fits inside the PDF.
    import pypdfium2 as pdfium

    for d in DOCS:
        path = CORPUS / d["file"]
        assert path.exists(), f"missing file: {path}"
        n_pages = len(pdfium.PdfDocument(path))
        for a, b in d["page_ranges"]:
            assert 1 <= a <= b <= n_pages, f"{d['doc_id']}: bad range {a}-{b} (pdf has {n_pages})"
        kept = sum(b - a + 1 for a, b in d["page_ranges"])
        print(f"OK {d['doc_id']:<18} {d['asset_model']:<8} {d['doc_type']:<9} "
              f"{kept:>3}/{n_pages} pages kept, offset {d['page_offset']}")
