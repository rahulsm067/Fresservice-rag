#!/usr/bin/env python3
"""
Core RAG: retrieval, prompt building, local LLM generation (Phi-3.5-mini-instruct).
"""
from __future__ import annotations
import json, os, math, argparse
from typing import List, Dict, Tuple
import faiss
import numpy as np
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

class RetrievedChunk(BaseModel):
    text: str
    url: str
    score: float

class RAGEngine:
    def __init__(self, index_path: str, store_path: str, model_name: str = "microsoft/Phi-3.5-mini-instruct", device: str = "cpu"):
        self.index = faiss.read_index(index_path)
        with open(store_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.docs = meta["docs"]
        self.embed_model_name = meta["model"]

        from sentence_transformers import SentenceTransformer
        self.embed_model = SentenceTransformer(self.embed_model_name)

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=None, device_map="auto")
        self.pipe = pipeline("text-generation", model=self.model, tokenizer=self.tok, device_map="auto")

    def embed(self, text: str) -> np.ndarray:
        vec = self.embed_model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
        return vec

    def retrieve(self, query: str, k: int = 5) -> List[RetrievedChunk]:
        vec = self.embed(query)
        scores, idxs = self.index.search(vec, k)
        out = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1: continue
            d = self.docs[int(idx)]
            out.append(RetrievedChunk(text=d["text"], url=d["url"], score=float(score)))
        return out

    @staticmethod
    def _make_prompt(query: str, chunks: List[RetrievedChunk]) -> str:
        sources = "\n\n".join([f"[{i+1}] URL: {c.url}\n{c.text}" for i, c in enumerate(chunks)])
        return f"""You are a helpful API documentation assistant for Freshservice.
Answer the user question **only** using the provided SOURCES. Quote the exact parameter names and include a step-by-step curl if requested. 
If the answer is not present, say you don't have enough information.
Always include a "Sources" section listing the cited URLs by their [number].

USER QUESTION:
{query}

SOURCES:
{sources}

Answer:
"""

    def generate(self, prompt: str, max_new_tokens: int = 600, temperature: float = 0.2) -> str:
        out = self.pipe(prompt, max_new_tokens=max_new_tokens, temperature=temperature, do_sample=temperature>0.0)[0]["generated_text"]
        # Return only the assistant part (after the prompt)
        return out[len(prompt):].strip()

    @staticmethod
    def confidence(chunks: List[RetrievedChunk]) -> float:
        if not chunks: return 0.0
        return float(sum(c.score for c in chunks) / len(chunks))

def run_cli(index="data/index.faiss", store="data/store.json", model="microsoft/Phi-3.5-mini-instruct"):
    import sys
    if len(sys.argv) < 2:
        print("Usage: python rag_cli.py \"your question\"")
        return
    q = sys.argv[1]
    engine = RAGEngine(index, store, model)
    chunks = engine.retrieve(q, k=5)
    prompt = engine._make_prompt(q, chunks)
    answer = engine.generate(prompt)
    conf = engine.confidence(chunks)
    print(answer)
    print("\n---")
    print(f"Confidence: {conf:.3f}")
    print("Cited sources:")
    for i,c in enumerate(chunks,1):
        print(f"[{i}] {c.url} (score={c.score:.3f})")

if __name__ == "__main__":
    run_cli()
