# CCE Assistant (cloud demo)

Streamlit demo of a troubleshooting assistant for vaccine refrigerators (TCW 2000 AC, TCW 3000 AC)
and WHO *Immunization in Practice*, Module 2. Puskesmas immunization officers ask in Indonesian;
answers are numbered steps in Indonesian, each step with document + printed page.

This is the **cloud version** of the PoC: Gemini API (translation, answers, embeddings) instead of
local Ollama/Qwen3 + bge-m3 + bge-reranker (which need a GPU PC). It is exported from the main
project by `export_cloud.py`; edit the code there, not here.

## Run
1. `pip install -r requirements.txt`
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put in your `GEMINI_API_KEY`.
3. `streamlit run app.py`

## Streamlit Community Cloud
Main file `app.py`, Python 3.12; paste the secrets (`GEMINI_API_KEY`) in App settings -> Secrets.

## Contents
- `qdrant_cloud/`: 132 chunks embedded with `gemini-embedding-001` (768 dims), Qdrant local mode
- `page_images/`: the cited manual pages (JPEG) shown by the page chips
- `check_search.py`, `check_answer.py`: smoke tests (4 answerable + 4 must-refuse questions)

The manual page images are excerpts of B Medical Systems and WHO documents: keep this repo private.
