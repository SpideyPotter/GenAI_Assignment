#!/usr/bin/env python3
"""
experiment_chunking.py — Compare retrieval quality at different chunk sizes.

Chunks a random sample of TNAU pages at three word-count settings
(200 / 400 / 600 words), builds small in-memory FAISS indices for each,
runs a fixed test-query suite, and prints a comparison table.

Satisfies the "use different chunk sizes" requirement.

Run:
    python3 experiment_chunking.py
    python3 experiment_chunking.py --n-pages 200 --device cpu
"""

import os
import re
import json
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
EMBED_MODEL = os.getenv("EMBED_MODEL",  "BAAI/bge-large-en-v1.5")
EMBED_DEV   = os.getenv("EMBED_DEVICE", "cuda")
SEED        = 42

CHUNK_CONFIGS = [
    {"size": 200, "overlap": 25,  "label": "Small  (200w / 25w overlap)"},
    {"size": 400, "overlap": 50,  "label": "Medium (400w / 50w overlap)  ← current"},
    {"size": 600, "overlap": 100, "label": "Large  (600w / 100w overlap)"},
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
log = logging.getLogger("exp_chunks")

# ---------------------------------------------------------------------------
# Chunking helpers
# ---------------------------------------------------------------------------

_SENT_RE = re.compile(r'(?<=[.!?])\s+')


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    sentences   = split_sentences(text)
    if not sentences:
        return []
    word_counts = [len(s.split()) for s in sentences]
    chunks      = []
    start       = 0

    while start < len(sentences):
        wc  = 0
        end = start
        while end < len(sentences) and wc + word_counts[end] <= chunk_size:
            wc  += word_counts[end]
            end += 1
        if end == start:
            end = start + 1
        chunks.append(" ".join(sentences[start:end]).strip())

        advance = max(chunk_size - overlap, 1)
        consumed, next_start = 0, start
        while next_start < end and consumed < advance:
            consumed += word_counts[next_start]
            next_start += 1
        start = max(next_start, start + 1)

    return [c for c in chunks if c.strip()]


# ---------------------------------------------------------------------------
# Build in-memory FAISS index for a chunk config
# ---------------------------------------------------------------------------

def build_index(pages: list[dict], chunk_size: int, overlap: int,
                embedder: SentenceTransformer) -> tuple[faiss.Index, list[dict]]:
    texts = []
    meta  = []
    for page in pages:
        text = page.get("text", "").strip()
        if not text:
            continue
        for i, chunk in enumerate(chunk_text(text, chunk_size, overlap)):
            texts.append(chunk)
            meta.append({"url": page.get("url", ""),
                         "title": page.get("title", ""),
                         "text": chunk})

    if not texts:
        return None, []

    vecs = embedder.encode(texts, normalize_embeddings=True,
                           show_progress_bar=False, batch_size=128).astype(np.float32)
    dim  = vecs.shape[1]
    idx  = faiss.IndexFlatIP(dim)
    idx.add(vecs)
    return idx, meta


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------

def query_index(index: faiss.Index, meta: list[dict],
                embedder: SentenceTransformer, query: str, n: int = 5) -> list[dict]:
    vec = embedder.encode(query, normalize_embeddings=True,
                          show_progress_bar=False).astype(np.float32).reshape(1, -1)
    scores, indices = index.search(vec, n * 2)
    results    = []
    seen_urls  : set[str] = set()
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        m   = meta[idx]
        url = m.get("url", "")
        if url in seen_urls:
            continue
        seen_urls.add(url)
        results.append({"score": float(score), "title": m.get("title", ""),
                        "text": m.get("text", ""), "url": url})
        if len(results) >= n:
            break
    return results


def avg_top1_score(index, meta, embedder, queries, n=5) -> float:
    if index is None:
        return 0.0
    scores = []
    for q in queries:
        results = query_index(index, meta, embedder, q, n)
        if results:
            scores.append(results[0]["score"])
    return sum(scores) / len(scores) if scores else 0.0


def avg_chunk_words(pages: list[dict], chunk_size: int, overlap: int) -> float:
    total, count = 0, 0
    for page in pages:
        text = page.get("text", "").strip()
        if not text:
            continue
        for c in chunk_text(text, chunk_size, overlap):
            total += len(c.split())
            count += 1
    return total / count if count else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-pages", type=int, default=500,
                        help="Number of rich pages to sample")
    parser.add_argument("--device",  default=EMBED_DEV)
    args = parser.parse_args()

    if not INPUT_PATH.exists():
        log.error("Input not found: %s", INPUT_PATH)
        raise SystemExit(1)

    # -- Load rich-quality pages --
    log.info("Loading pages from %s ...", INPUT_PATH)
    pages = []
    with open(INPUT_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            if doc.get("metadata", {}).get("quality") == "rich":
                pages.append(doc)

    random.seed(SEED)
    random.shuffle(pages)
    pages = pages[:args.n_pages]
    log.info("Using %d rich pages", len(pages))

    # -- Load embedder --
    log.info("Loading embedding model: %s on %s", EMBED_MODEL, args.device)
    embedder = SentenceTransformer(EMBED_MODEL, device=args.device)

    # -- Run experiments --
    results_table = []
    for cfg in CHUNK_CONFIGS:
        size, overlap, label = cfg["size"], cfg["overlap"], cfg["label"]
        log.info("Building index for chunk_size=%d overlap=%d ...", size, overlap)

        index, meta = build_index(pages, size, overlap, embedder)
        n_chunks     = len(meta)
        avg_words    = avg_chunk_words(pages, size, overlap)
        top1_score   = avg_top1_score(index, meta, embedder, TEST_QUERIES)

        results_table.append({
            "label":      label,
            "chunk_size": size,
            "n_chunks":   n_chunks,
            "avg_words":  round(avg_words, 1),
            "avg_top1":   round(top1_score, 4),
        })
        log.info("  chunks=%d  avg_words=%.1f  avg_top1_score=%.4f",
                 n_chunks, avg_words, top1_score)

    # -- Print comparison table --
    print("\n" + "="*78)
    print("  Chunk Size Experiment — %d pages, %d test queries, model: %s"
          % (len(pages), len(TEST_QUERIES), EMBED_MODEL))
    print("="*78)
    print(f"  {'Config':<42} {'Chunks':>7} {'AvgWords':>9} {'AvgTop1Score':>13}")
    print("  " + "-"*74)
    for r in results_table:
        print(f"  {r['label']:<42} {r['n_chunks']:>7} {r['avg_words']:>9.1f} {r['avg_top1']:>13.4f}")
    print("="*78)

    # -- Per-query breakdown (top-3 config) --
    best = max(results_table, key=lambda x: x["avg_top1"])
    print(f"\n  Best config by avg top-1 score: {best['label']}")

    print("\n  Per-query scores for each chunk config:")
    print(f"  {'Query':<52} " + "  ".join(f"{c['size']}w" for c in CHUNK_CONFIGS))
    print("  " + "-"*74)

    # Rebuild indices for per-query comparison
    indices = []
    for cfg in CHUNK_CONFIGS:
        idx, meta = build_index(pages, cfg["size"], cfg["overlap"], embedder)
        indices.append((idx, meta))

    for q in TEST_QUERIES:
        row = f"  {q[:50]:<52}"
        for (idx, meta), cfg in zip(indices, CHUNK_CONFIGS):
            res   = query_index(idx, meta, embedder, q, n=1) if idx else []
            score = f"{res[0]['score']:.4f}" if res else "  n/a "
            row  += f"  {score}"
        print(row)
    print("="*78)


if __name__ == "__main__":
    main()
