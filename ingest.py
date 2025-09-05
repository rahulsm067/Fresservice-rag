#!/usr/bin/env python3
"""
Ingest scraped HTML/MD and build a FAISS index with sentence-transformers embeddings.
"""
from __future__ import annotations
import argparse, os, json, re
from typing import List, Dict, Tuple
from bs4 import BeautifulSoup
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import regex as regex

def html_to_markdown(html: str) -> str:
    # Very light HTML -> text/markdown-ish
    soup = BeautifulSoup(html, "html.parser")
    # remove scripts/styles
    for bad in soup(["script","style","noscript"]):
        bad.decompose()
    # newlines around headings
    for h in soup.find_all(["h1","h2","h3","h4","h5","h6"]):
        h.insert_before("\n\n")
        h.insert_after("\n\n")
    text = soup.get_text("\n", strip=True)
    # collapse newlines
    text = regex.sub(r"\n{3,}", "\n\n", text)
    return text

def chunk_text(text: str, max_tokens: int = 1000, overlap: int = 200) -> List[str]:
    # Simple token proxy: characters
    if len(text) <= max_tokens:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_tokens
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        if start < 0: start = 0
        if start >= len(text): break
    return chunks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="docs_raw")
    ap.add_argument("--index", default="data/index.faiss")
    ap.add_argument("--store", default="data/store.json")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = ap.parse_args()

    files = [os.path.join(args.docs, f) for f in os.listdir(args.docs) if f.endswith((".html",".htm",".md",".txt"))]
    files.sort()

    docs = []
    for fp in files:
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
        if fp.endswith((".html",".htm")):
            text = html_to_markdown(raw)
        else:
            text = raw
        # derive url from filename (we encoded it)
        url = os.path.basename(fp).replace("_","/")
        chunks = chunk_text(text, 1000, 200)
        for i, ch in enumerate(chunks):
            docs.append({"id": f"{url}#chunk-{i}", "url": url, "text": ch})

    if not docs:
        raise SystemExit("No documents found to ingest. Did you run scraper?")

    model = SentenceTransformer(args.model)
    embeddings = model.encode([d["text"] for d in docs], batch_size=64, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    os.makedirs(os.path.dirname(args.index), exist_ok=True)
    faiss.write_index(index, args.index)
    with open(args.store, "w", encoding="utf-8") as f:
        json.dump({"docs": docs, "model": args.model}, f)

    print(f"Indexed {len(docs)} chunks into {args.index}")

if __name__ == "__main__":
    main()
