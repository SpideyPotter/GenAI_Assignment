#!/usr/bin/env python3
"""
faiss_retrieval.py — Query the FAISS index and compare results with ChromaDB.

Demonstrates the "two vector databases" requirement by running the same queries
against both FAISS (flat exact search) and ChromaDB (HNSW approximate search)
and printing a side-by-side comparison.

Run:
    python3 faiss_retrieval.py
    python3 faiss_retrieval.py --query "blast disease management in rice" --n 5
    python3 faiss_retrieval.py --compare    # runs all test queries + timing
"""

import os
import json
import time
import argparse
import logging
from pathlib import Path

import numpy as np
import faiss
import chromadb
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

FAISS_DIR       = os.getenv("FAISS_DIR",       "faiss_index")
CHROMA_PATH     = os.getenv("CHROMA_PATH",     "chromadb")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "tnau_agri")
EMBED_MODEL     = os.getenv("EMBED_MODEL",     "BAAI/bge-large-en-v1.5")
EMBED_DEVICE    = os.getenv("EMBED_DEVICE",    "cuda")

TEST_QUERIES = [
    "harvesting moisture content for paddy rice",
    "blast disease symptoms and management in rice",
    "drip irrigation schedule for sugarcane",
    "organic farming practices for cotton",
    "fertilizer dose for ragi finger millet",
]

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("faiss_retrieval")

# ---------------------------------------------------------------------------
# FAISS retriever
# ---------------------------------------------------------------------------

class FAISSRetriever:
    def __init__(self, index_dir: str, embedder: SentenceTransformer):
        self.embedder  = embedder
        index_dir      = Path(index_dir)
        self.index     = faiss.read_index(str(index_dir / "vectors.index"))
        log.info("FAISS index loaded: %d vectors", self.index.ntotal)

        self.metadata: list[dict] = []
        with open(index_dir / "metadata.jsonl") as f:
            for line in f:
                self.metadata.append(json.loads(line))
        log.info("FAISS metadata loaded: %d records", len(self.metadata))

    def query(self, query_text: str, n: int = 5) -> list[dict]:
        vec = self.embedder.encode(
            query_text, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32).reshape(1, -1)

        scores, indices = self.index.search(vec, n)
        results = []
        seen_urls: set[str] = set()
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            meta = self.metadata[idx]
            url  = meta.get("url", "")
            if url in seen_urls:
                continue
            seen_urls.add(url)
            results.append({
                "score": float(score),
                "title": meta.get("title", ""),
                "url":   url,
                "text":  meta.get("text", "")[:200],
            })
        return results


# ---------------------------------------------------------------------------
# ChromaDB retriever
# ---------------------------------------------------------------------------

class ChromaRetriever:
    def __init__(self, chroma_path: str, collection_name: str,
                 embedder: SentenceTransformer):
        self.embedder   = embedder
        client          = chromadb.PersistentClient(path=chroma_path)
        self.collection = client.get_collection(collection_name)
        log.info("ChromaDB collection: %d chunks", self.collection.count())

    def query(self, query_text: str, n: int = 5) -> list[dict]:
        vec = self.embedder.encode(
            query_text, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

        raw  = self.collection.query(
            query_embeddings=[vec],
            n_results=n * 2,
            include=["documents", "metadatas", "distances"],
        )
        results   = []
        seen_urls: set[str] = set()
        for cid, text, meta, dist in zip(
            raw["ids"][0], raw["documents"][0],
            raw["metadatas"][0], raw["distances"][0],
        ):
            url = meta.get("url", "")
            if url in seen_urls:
                continue
            seen_urls.add(url)
            results.append({
                "score": round(1.0 - dist, 4),
                "title": meta.get("title", ""),
                "url":   url,
                "text":  text[:200],
            })
            if len(results) >= n:
                break
        return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def print_results(label: str, results: list[dict], latency_ms: float):
    print(f"\n  [{label}]  latency={latency_ms:.1f}ms  results={len(results)}")
    for i, r in enumerate(results, 1):
        print(f"    {i}. [{r['score']:.4f}] {r['title'][:70]}")
        print(f"       {r['text'][:100].strip()}...")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query",   default="", help="Single query to run")
    parser.add_argument("--n",       type=int, default=5)
    parser.add_argument("--compare", action="store_true",
                        help="Run all test queries and compare both DBs")
    args = parser.parse_args()

    # -- Load shared embedder --
    log.info("Loading embedding model: %s", EMBED_MODEL)
    embedder = SentenceTransformer(EMBED_MODEL, device=EMBED_DEVICE)

    # -- Init both retrievers --
    faiss_r  = FAISSRetriever(FAISS_DIR, embedder)
    chroma_r = ChromaRetriever(CHROMA_PATH, COLLECTION_NAME, embedder)

    queries = [args.query] if args.query else TEST_QUERIES if args.compare else TEST_QUERIES[:1]

    print("\n" + "="*70)
    print("  FAISS vs ChromaDB Retrieval Comparison")
    print("  Embedding model:", EMBED_MODEL)
    print("="*70)

    total_faiss_ms  = 0.0
    total_chroma_ms = 0.0

    for q in queries:
        print(f"\n  Query: \"{q}\"")
        print("  " + "-"*66)

        t0 = time.perf_counter()
        f_results = faiss_r.query(q, args.n)
        faiss_ms  = (time.perf_counter() - t0) * 1000
        total_faiss_ms += faiss_ms

        t0 = time.perf_counter()
        c_results = chroma_r.query(q, args.n)
        chroma_ms = (time.perf_counter() - t0) * 1000
        total_chroma_ms += chroma_ms

        print_results("FAISS  (flat-IP, exact)", f_results, faiss_ms)
        print_results("ChromaDB (HNSW, approx)", c_results, chroma_ms)

    if len(queries) > 1:
        print("\n" + "="*70)
        print(f"  Avg latency over {len(queries)} queries:")
        print(f"    FAISS   : {total_faiss_ms/len(queries):.1f} ms")
        print(f"    ChromaDB: {total_chroma_ms/len(queries):.1f} ms")
        print("="*70)


if __name__ == "__main__":
    main()
