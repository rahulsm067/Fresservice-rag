# Freshservice API RAG (Free & Local)

This project scrapes the Freshservice API docs (starting at **ticket attributes**) and builds a Retrieval Augmented Generation (RAG) system using only **free** resources. It runs fully **offline/local** once the docs are scraped.

## Stack (all free)
- **Scraper**: `requests` + `beautifulsoup4` (+ robust retries)  
- **Text cleaning**: `trafilatura` fallback (optional)  
- **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`)  
- **Vector DB**: `faiss-cpu`  
- **LLM**: `microsoft/Phi-3.5-mini-instruct` via `transformers` (CPU okay; small & free)  
- **UI (optional)**: `streamlit`

> Note: The official docs host sometimes throttles/blockers crawlers. The scraper includes polite headers, rate-limiting, robots check, and retries. You must run it from a network that can reach the docs.

## Quickstart

```bash
# 1) Create venv (recommended)
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Scrape (starts from the ticket attributes section)
python scraper.py --start https://api.freshservice.com/#ticket_attributes --allow api.freshservice.com --also-allow support.freshservice.com --out docs_raw --max-pages 60

# 4) Ingest & build vector index
python ingest.py --docs docs_raw --index data/index.faiss --store data/store.json

# 5) Ask questions (CLI)
python rag_cli.py "Give me the curl command to create a ticket."

# 6) Optional UI
streamlit run app/streamlit_app.py
```

## What you get
- **Cited answers** with **top-k source chunks** and a **confidence score** (average similarity of retrieved chunks).
- Works fully **offline** after scraping (no paid APIs).
- Clear, maintainable Python code with docstrings and type hints.

## Project layout
```
freshservice-rag/
├── scraper.py
├── ingest.py
├── rag_core.py
├── rag_cli.py
├── requirements.txt
├── app/
│   └── streamlit_app.py
├── data/          # FAISS index + metadata
└── docs_raw/      # scraped HTML/Markdown (created by scraper)
```
