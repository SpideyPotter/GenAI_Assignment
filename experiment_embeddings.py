#!/usr/bin/env python3
"""
experiment_embeddings.py — Compare multiple embedding models for RAG retrieval.

Builds a small in-memory FAISS index for each embedding model using the same
set of sampled TNAU chunks, then runs a fixed query suite and reports retrieval
quality metrics side-by-side.

Satisfies the "use different embedding models / try different embedding dimensions"
requirement.

Models compared (all HuggingFace, no API key needed):
  1. BAAI/bge-large-en-v1.5    — 1024-dim, current production model
  2. BAAI/bge-base-en-v1.5     — 768-dim,  lighter BGE variant
  3. all-MiniLM-L6-v2          — 384-dim,  fast small model

Run:
    python3 experiment_embeddings.py
    python3 experiment_embeddings.py --n-pages 300 --device cpu
    python3 experiment_embeddings.py --models "BAAI/bge-large-en-v1.5,intfloat/e5-base-v2"
"""

import os
import re
import json
import time
import random
import argparse
import logging
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

INPUT_PATH  = Path("tnau/processed_documents.jsonl")
EMBED_DEV   = os.getenv("EMBED_DEVICE", "cuda")
SEED        = 42
CHUNK_SIZE  = 400
OVERLAP     = 50

DEFAULT_MODELS = [
    "BAAI/bge-large-en-v1.5",   # 1024-dim — current
    "BAAI/bge-base-en-v1.5",    # 768-dim
    "all-MiniLM-L6-v2",         # 384-dim  — fast baseline
]

TEST_QUERIES = [
    "harvesting moisture content for paddy",
    "blast disease symptoms and management in rice",
    "drip irrigation schedule for sugarcane",
    "organic farming cotton pest control",
    "fertilizer schedule finger millet ragi",
    "seed treatment groundnut before sowing",
    "weed management greengram blackgram",
    "storage pest control grain warehouse",
]

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("exp_embed")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SENT_RE = re.compile(r'(?<=[.!?])\s+')

def chunk_text(text: str) -> list[str]:
    sentences   = [s.strip() for s in _SENT_RE.split(text) if s.strip()]
    word_counts = [len(s.split()) for s in sentences]
    chunks, start = [], 0
    while start < len(sentences):
        wc, end = 0, start
        while end < len(sentences) and wc + word_counts[end] <= CHUNK_SIZE:
            wc += word_counts[end]; end += 1
        if end == start: end = start + 1
        chunks.append(" ".join(sentences[start:end]).strip())
        advance, consumed, next_start = max(CHUNK_SIZE - OVERLAP, 1), 0, start
        while next_start < end and consumed < advance:
            consumed += word_counts[next_start]; next_start += 1
        start = max(next_start, start + 1)
    return [c for c in chunks if c.strip()]


def load_pages(path: Path, n: int, seed: int) -> list[dict]:
    pages = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            doc = json.loads(line)
            if doc.get("metadata", {}).get("quality") == "rich":
                pages.append(doc)
    random.seed(seed)
    random.shuffle(pages)
    return pages[:n]


def build_chunks(pages: list[dict]) -> tuple[list[str], list[dict]]:
    texts, meta = [], []
    for page in pages:
        text = page.get("text", "").strip()
        if not text: continue
        for i, c in enumerate(chunk_text(text)):
            texts.append(c)
            meta.append({"url": page.get("url",""), "title": page.get("title","")})
    return texts, meta


def build_faiss(texts: list[str], embedder: SentenceTransformer,
                batch_size: int = 128) -> faiss.Index:
    vecs = embedder.encode(texts, normalize_embeddings=True,
                           show_progress_bar=True, batch_size=batch_size).astype(np.float32)
    idx  = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs)
    return idx


def query(index: faiss.Index, meta: list[dict],
          embedder: SentenceTransformer, q: str, n: int = 5) -> list[dict]:
    vec = embedder.encode(q, normalize_embeddings=True,
                          show_progress_bar=False).astype(np.float32).reshape(1, -1)
    scores, idxs = index.search(vec, n * 2)
    results, seen = [], set()
    for score, i in zip(scores[0], idxs[0]):
        if i < 0: continue
        url = meta[i].get("url", "")
        if url in seen: continue
        seen.add(url)
        results.append({"score": float(score), "title": meta[i].get("title",""), "url": url})
        if len(results) >= n: break
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-pages",   type=int, default=400)
    parser.add_argument("--device",    default=EMBED_DEV)
    parser.add_argument("--models",    default=",".join(DEFAULT_MODELS),
                        help="Comma-separated model IDs")
    args = parser.parse_args()

    model_ids = [m.strip() for m in args.models.split(",")]

    if not INPUT_PATH.exists():
        log.error("Input not found: %s", INPUT_PATH)
        raise SystemExit(1)

    log.info("Loading %d pages ...", args.n_pages)
    pages = load_pages(INPUT_PATH, args.n_pages, SEED)
    log.info("Building chunks (size=%d, overlap=%d) ...", CHUNK_SIZE, OVERLAP)
    texts, meta = build_chunks(pages)
    log.info("Total chunks: %d", len(texts))

    results_per_model = {}

    for model_id in model_ids:
        short = model_id.split("/")[-1]
        log.info("\n--- Model: %s ---", model_id)

        t_load = time.perf_counter()
        embedder = SentenceTransformer(model_id, device=args.device)
        dim      = embedder.get_sentence_embedding_dimension()
        load_ms  = (time.perf_counter() - t_load) * 1000

        log.info("Dimension: %d  load=%.0fms", dim, load_ms)

        t_idx = time.perf_counter()
        index = build_faiss(texts, embedder)
        idx_ms = (time.perf_counter() - t_idx) * 1000
        log.info("Indexed %d chunks in %.0fms", index.ntotal, idx_ms)

        query_results = {}
        total_q_ms = 0.0
        top1_scores = []

        for q in TEST_QUERIES:
            t_q = time.perf_counter()
            res = query(index, meta, embedder, q, n=5)
            q_ms = (time.perf_counter() - t_q) * 1000
            total_q_ms += q_ms
            if res:
                top1_scores.append(res[0]["score"])
            query_results[q] = res

        results_per_model[model_id] = {
            "dim":        dim,
            "n_chunks":   index.ntotal,
            "idx_ms":     round(idx_ms),
            "avg_q_ms":   round(total_q_ms / len(TEST_QUERIES), 1),
            "avg_top1":   round(sum(top1_scores)/len(top1_scores), 4) if top1_scores else 0.0,
            "per_query":  {q: (r[0]["score"] if r else 0.0) for q, r in query_results.items()},
        }

        del embedder, index   # free VRAM between models

    # -- Print comparison table --
    print("\n" + "="*88)
    print("  Embedding Model Comparison — %d pages / %d chunks / %d queries"
          % (len(pages), len(texts), len(TEST_QUERIES)))
    print("="*88)
    header = f"  {'Model':<30} {'Dim':>5} {'Chunks':>7} {'IdxTime':>9} {'AvgQTime':>9} {'AvgTop1':>9}"
    print(header)
    print("  " + "-"*84)
    for mid, r in results_per_model.items():
        short = mid.split("/")[-1][:28]
        print(f"  {short:<30} {r['dim']:>5} {r['n_chunks']:>7} "
              f"{r['idx_ms']:>7}ms {r['avg_q_ms']:>7.1f}ms {r['avg_top1']:>9.4f}")
    print("="*88)

    # -- Per-query breakdown --
    print("\n  Per-query top-1 scores:")
    col_w = 10
    shorts = [mid.split("/")[-1][:col_w-1] for mid in model_ids]
    print(f"  {'Query':<50} " + " ".join(f"{s:>{col_w}}" for s in shorts))
    print("  " + "-"*84)
    for q in TEST_QUERIES:
        row = f"  {q[:48]:<50}"
        for mid in model_ids:
            score = results_per_model[mid]["per_query"].get(q, 0.0)
            row  += f" {score:>{col_w}.4f}"
        print(row)
    print("="*88)


if __name__ == "__main__":
    main()
