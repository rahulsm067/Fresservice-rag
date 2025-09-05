import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
from dotenv import load_dotenv  

# Load .env variables
load_dotenv()

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
embedder = SentenceTransformer(EMBED_MODEL)

HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY")
if HF_TOKEN is None:
    raise ValueError("Please set your Hugging Face token via environment variable HUGGINGFACE_API_KEY")

MODEL_NAME = os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")
hf_client = InferenceClient(token=HF_TOKEN)


def embed_text(texts):
    if isinstance(texts, str):
        texts = [texts]
    return embedder.encode(texts, normalize_embeddings=True)


class RagEngine:
    def __init__(self, index_path="data/index.faiss", store_path="data/store.json", k=3):
        # Load FAISS index
        self.index = faiss.read_index(index_path)

        # Load metadata store
        with open(store_path, "r", encoding="utf-8") as f:
            self.store = json.load(f)

        self.k = k

    def retrieve(self, query):
        """Return top-k relevant doc chunks for a query"""
        q_emb = embed_text(query)
        D, I = self.index.search(np.array([q_emb[0]]).astype("float32"), self.k)

        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or str(idx) not in self.store:
                continue
            entry = self.store[str(idx)]
            results.append({
                "score": float(score),
                "text": entry["text"],
                "source": entry["source"]
            })
        return results

    def answer(self, query):
        """Retrieve docs + generate answer using Hugging Face Inference API"""
        retrieved = self.retrieve(query)

        # Build context for the model
        context = "\n\n".join([f"Source: {r['source']}\n{r['text']}" for r in retrieved])
        prompt = (
            f"Answer the following question based only on the Freshservice API docs.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\nAnswer:"
        )

        try:
            # ✅ Try chat_completion first
            response = hf_client.chat_completion(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant answering based on Freshservice API docs."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=500,
            )
            answer = response.choices[0].message.content

        except Exception:
            # ✅ Fallback to text_generation
            response = hf_client.text_generation(
                model=MODEL_NAME,
                prompt=prompt,
                max_new_tokens=500,
                temperature=0.7,
            )
            answer = response

        return {
            "query": query,
            "answer": answer,
            "sources": [r["source"] for r in retrieved],
            "confidence": float(np.mean([r["score"] for r in retrieved])) if retrieved else 0.0,
        }
