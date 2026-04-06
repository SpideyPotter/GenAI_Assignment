#!/usr/bin/env python3
"""
build_faiss_index.py — Build a FAISS flat index as a second vector database,
alongside the existing ChromaDB index.

This satisfies the "at least two vector databases" requirement by providing
FAISS (IndexFlatIP — exact cosine search on L2-normalised vectors) as an
alternative retrieval backend.

Input:   tnau/final_documents.jsonl  (same source as build_index.py)
Output:  faiss_index/
           vectors.index   — FAISS IndexFlatIP binary
           metadata.jsonl  — parallel chunk metadata (id, url, title, text, meta)
           config.json     — embedding model + dimension info

Run:
    python3 build_faiss_index.py
    python3 build_faiss_index.py --input tnau/final_documents.jsonl
    python3 build_faiss_index.py --batch-size 512 --device cpu

Retrieve later with faiss_retrieval.py.
"""

import os
import json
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

DEFAULT_INPUT   = "tnau/final_documents.jsonl"
DEFAULT_OUT_DIR = "faiss_index"
EMBED_MODEL     = os.getenv("EMBED_MODEL",     "BAAI/bge-large-en-v1.5")
EMBED_DEVICE    = os.getenv("EMBED_DEVICE",    "cuda")
EMBED_CACHE_DIR = os.getenv("EMBED_CACHE_DIR", "")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("build_faiss")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",      default=DEFAULT_INPUT)
    parser.add_argument("--out-dir",    default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device",     default=EMBED_DEVICE)
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir    = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        log.error("Input not found: %s", input_path)
        raise SystemExit(1)

    # -- Load embedding model --
    log.info("Loading embedding model: %s on %s", EMBED_MODEL, args.device)
    em_kwargs = {"device": args.device}
    if EMBED_CACHE_DIR:
        em_kwargs["cache_folder"] = EMBED_CACHE_DIR
    embedder  = SentenceTransformer(EMBED_MODEL, **em_kwargs)
    dim       = embedder.get_sentence_embedding_dimension()
    log.info("Embedding dimension: %d", dim)

    # -- Read all chunks --
    log.info("Reading chunks from %s ...", input_path)
    chunks = []
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunks.append(json.loads(line))
    log.info("Total chunks: %d", len(chunks))

    # -- Build FAISS index (flat inner-product; vectors normalised → cosine) --
    index = faiss.IndexFlatIP(dim)

    meta_path = out_dir / "metadata.jsonl"
    texts     = [c.get("text", "") for c in chunks]
    ids       = [c.get("chunk_id", f"chunk_{i}") for i, c in enumerate(chunks)]

    log.info("Embedding and indexing in batches of %d ...", args.batch_size)
    all_vectors = []
    with open(meta_path, "w") as meta_f:
        for i, chunk in enumerate(chunks):
            meta_row = {
                "faiss_idx": i,
                "chunk_id":  ids[i],
                "url":       chunk.get("url", ""),
                "title":     chunk.get("title", ""),
                "text":      texts[i],
                "metadata":  chunk.get("metadata", {}),
            }
            meta_f.write(json.dumps(meta_row, ensure_ascii=False) + "\n")

    for batch_start in tqdm(range(0, len(texts), args.batch_size), desc="Embedding"):
        batch_end  = min(batch_start + args.batch_size, len(texts))
        batch_text = texts[batch_start:batch_end]
        vecs = embedder.encode(
            batch_text,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=args.batch_size,
        ).astype(np.float32)
        index.add(vecs)

    # -- Save FAISS index --
    index_path = out_dir / "vectors.index"
    faiss.write_index(index, str(index_path))
    log.info("FAISS index saved: %s  (%d vectors, dim=%d)", index_path, index.ntotal, dim)

    # -- Save config --
    config = {
        "embed_model": EMBED_MODEL,
        "dimension":   dim,
        "n_vectors":   index.ntotal,
        "index_type":  "IndexFlatIP (exact cosine, L2-normalised)",
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    log.info("Done. Index written to %s/", out_dir)
    log.info("Use faiss_retrieval.py to query this index.")


if __name__ == "__main__":
    main()
