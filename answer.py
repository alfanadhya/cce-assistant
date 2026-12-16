"""Phase 3 - answer a question from the top 5 chunks, or refuse.

answer(question, model):
  1. search() -> top 5 chunks (Phase 2)
  2. gate A: best rerank score < RERANK_MIN            -> refuse (reason "low_score")
  3. LLM writes numbered steps in Indonesian, one [Sx] source per step,
     or exactly TIDAK_CUKUP                             -> refuse (reason "llm_insufficient")
  4. code checks every [Sx] (numbers in the step must be in the cited chunk, else the citation
     is moved to the chunk that has them) and turns it into "(document, hlm. N)" itself,
     so the LLM can never invent a page number. Steps without a valid source are dropped;
     no step left                                       -> refuse (reason "no_valid_citation")
"""
import re

from docs_config import ANSWER_MODEL, DOCS_BY_ID, GATE_MIN, REFUSAL
from llm import chat
from retrieval import search

INSUFFICIENT = "TIDAK_CUKUP"

SYSTEM_PROMPT = f"""You help immunization officers at Indonesian health centres (puskesmas) with vaccine
refrigerators and the cold chain. Answer ONLY from the numbered sources given by the user.

Rules:
1. If the sources do not contain the information needed to answer the question, reply with exactly
   {INSUFFICIENT} and nothing else. Do not use outside knowledge. Do not guess.
   The sources may describe a different device than the one asked about: then also reply {INSUFFICIENT}.
2. Otherwise answer in Bahasa Indonesia as a numbered list of short steps: "1. ...", "2. ...".
   If the question asks what something means, step 1 explains the meaning.
   ONE action per step: split long instructions into several short steps.
   Use correct, simple Indonesian that an immunization officer understands (e.g. freeze = bekukan).
3. End EVERY step with the source it comes from, like [S2]. Use only S1-S5. Never write page numbers.
4. Keep button names, switch positions, display messages, error codes, model names and part numbers
   in English exactly as in the source (for example SET, ON/OFF, F1, "Alarm", TCW 2000 AC).
5. Start a step with (!) if it must be done IMMEDIATELY to protect the vaccines
   (for example: keep the lid closed, move the vaccines to another fridge or cold box).
6. No introduction and no closing sentence. Only the numbered steps."""

STEP_LINE = re.compile(r"^\s*(\d+)[.)]\s+(.+)$")
BRACKET = re.compile(r"\s*\[([^\]]*S\s*\d[^\]]*)\]")      # [S2], [S1, S3], [S1][S2]


def cite_label(chunk):
    return f"{DOCS_BY_ID[chunk['doc_id']]['cite']}, hlm. {chunk['printed_page']}"


def build_sources(results):
    parts = []
    for i, r in enumerate(results, start=1):
        parts.append(f"[S{i}] {DOCS_BY_ID[r['doc_id']]['cite']} - {r['section']}\n{r['text']}")
    return "\n\n".join(parts)


CJK = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")   # Qwen sometimes slips into Chinese


def call_llm(question, sources, note=""):
    # 5 chunks x <=800 tokens must fit -> max_ctx 8192 for Ollama
    return chat(f"SOURCES:\n\n{sources}\n\nQUESTION: {question}{note}", system=SYSTEM_PROMPT,
                local_model=ANSWER_MODEL, max_ctx=8192)


# Fallback for "Do this now": small models rarely use the (!) mark, so these phrases also count.
URGENT_PHRASES = re.compile(
    r"pindahkan vaksin|jangan (?:membuka|buka)|tutup kembali|tetap tertutup|cold[- ]?box|vaccine carrier|termos",
    re.I)
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def numbers(text):
    return {n.replace(",", ".") for n in NUMBER.findall(text)}


def ground(text, cited, results, question=""):
    """Every number in a step (6 mm, +8 °C, 10-15 detik, F1) must appear in the cited chunk.
    Returns the source numbers to use, or [] if the numbers are in no top-5 chunk (invented)."""
    nums = numbers(text) - numbers(question)        # numbers the user gave (9.2 °C, 35 min) are fine
    if not nums or all(nums <= numbers(results[n - 1]["text"]) for n in cited):
        return cited
    found = [i for i, r in enumerate(results, start=1) if nums <= numbers(r["text"])]
    return found[:1]


def parse_steps(raw, results, question=""):
    """Keep numbered steps that cite valid sources; replace [Sx] by (document, hlm. N)."""
    steps = []
    for line in raw.splitlines():
        m = STEP_LINE.match(line)
        if not m:
            continue
        text = m.group(2)
        nums = [int(n) for b in BRACKET.findall(text) for n in re.findall(r"S\s*(\d)", b)]
        valid = [n for n in dict.fromkeys(nums) if 1 <= n <= len(results)]
        if not valid:
            continue                                    # no (valid) source -> drop the step
        text = BRACKET.sub("", text).strip()
        urgent = text.startswith("(!)") or bool(URGENT_PHRASES.search(text))
        text = text.removeprefix("(!)").strip()
        grounded = ground(text, valid, results, question)
        if not grounded:
            continue                                    # a number no source contains -> drop
        fixed, valid = grounded != valid, grounded
        sources = [results[n - 1] for n in valid]
        steps.append({"text": text, "urgent": urgent, "sources": [cite_label(s) for s in sources],
                      "citation_fixed": fixed,
                      "pages": [{"doc_id": s["doc_id"], "pdf_page": s["pdf_page"], "printed_page": s["printed_page"],
                                 "label": cite_label(s)} for s in sources],
                      "chunks": [f"{s['doc_id']}#{s['section']}" for s in sources]})
    return steps


def refusal(out, reason, raw=""):
    return {"question": out["question"], "question_en": out["question_en"], "model": out["model"],
            "refused": True, "reason": reason, "answer": REFUSAL, "steps": [],
            "results": out["results"], "llm_raw": raw}


def answer(question, model, client=None):
    out = search(question, model, client=client)
    results = out["results"]
    best = max((r["rerank_score"] for r in results), default=0.0)
    if best < GATE_MIN:
        return refusal(out, "low_score")

    raw = call_llm(question, build_sources(results))
    if CJK.search(raw):   # one retry with an explicit reminder
        raw = call_llm(question, build_sources(results),
                       "\n\n(Write only in Bahasa Indonesia; keep English only for labels. No Chinese characters.)")
    if INSUFFICIENT in raw:
        return refusal(out, "llm_insufficient", raw)

    steps = parse_steps(raw, results, question)
    if not steps:
        return refusal(out, "no_valid_citation", raw)

    lines = [f"{i}. {s['text']} ({'; '.join(s['sources'])})" for i, s in enumerate(steps, start=1)]
    return {"question": question, "question_en": out["question_en"], "model": model,
            "refused": False, "reason": "ok", "answer": "\n".join(lines), "steps": steps,
            "results": results, "llm_raw": raw}
