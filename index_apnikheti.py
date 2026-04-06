#!/usr/bin/env python3
"""
index_apnikheti.py — Chunk and index ApniKheti data into the existing ChromaDB collection.

Reads:   apnikheti/processed_apnikheti.jsonl
Writes:  chromadb/ (same collection as rag_server: tnau_agri)

Each ApniKheti document is chunked with the same 400-word / 50-word-overlap
strategy used for TNAU data, then embedded with BGE-large and upserted into
the existing ChromaDB collection.  Chunks are tagged with source="apnikheti"
so they can be filtered separately if needed.

Run:
    python3 index_apnikheti.py
    python3 index_apnikheti.py --dry-run      # chunk + print, no DB write
    python3 index_apnikheti.py --batch-size 64

Env vars (mirrors rag_server.py):
    CHROMA_PATH       (default: chromadb)
    COLLECTION_NAME   (default: tnau_agri)
    EMBED_MODEL       (default: BAAI/bge-large-en-v1.5)
    EMBED_DEVICE      (default: cuda)
    EMBED_CACHE_DIR   (default: "")
"""

import os
import re
import json
import hashlib
import argparse
import logging
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

INPUT_PATH      = Path("apnikheti/processed_apnikheti.jsonl")
CHROMA_PATH     = os.getenv("CHROMA_PATH",     "chromadb")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "tnau_agri")
EMBED_MODEL     = os.getenv("EMBED_MODEL",      "BAAI/bge-large-en-v1.5")
EMBED_DEVICE    = os.getenv("EMBED_DEVICE",     "cuda")
EMBED_CACHE_DIR = os.getenv("EMBED_CACHE_DIR",  "")

CHUNK_SIZE    = 400   # words per chunk (same as TNAU pipeline)
CHUNK_OVERLAP = 50    # word overlap between consecutive chunks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("index_apnikheti")

# ---------------------------------------------------------------------------
# Chunking (mirrors chunk.py logic)
# ---------------------------------------------------------------------------

_SENT_RE = re.compile(r'(?<=[.!?])\s+')

def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
                overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping word-count chunks at sentence boundaries."""
    sentences = _split_sentences(text)
    if not sentences:
        return []

    # Build word-count prefix sums for sentences
    word_counts = [len(s.split()) for s in sentences]

    chunks  = []
    start   = 0

    while start < len(sentences):
        word_total = 0
        end = start
        while end < len(sentences) and word_total + word_counts[end] <= chunk_size:
            word_total += word_counts[end]
            end += 1
        # If a single sentence exceeds chunk_size, take it alone
        if end == start:
            end = start + 1

        chunk_text = " ".join(sentences[start:end]).strip()
        if chunk_text:
            chunks.append(chunk_text)

        # Advance start by (chunk_size - overlap) words
        advance_words = max(chunk_size - overlap, 1)
        consumed = 0
        next_start = start
        while next_start < end and consumed < advance_words:
            consumed += word_counts[next_start]
            next_start += 1
        if next_start == start:
            next_start = start + 1   # prevent infinite loop
        start = next_start

    return chunks


def _chunk_id(url: str, index: int) -> str:
    url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
    return f"apni_{url_hash}_c{index}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run",    action="store_true",
                        help="Print chunks without writing to ChromaDB")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Embedding batch size")
    args = parser.parse_args()

    if not INPUT_PATH.exists():
        log.error("Input file not found: %s", INPUT_PATH)
        raise SystemExit(1)

    # -- Load documents --
    log.info("Loading documents from %s", INPUT_PATH)
    docs = []
    with open(INPUT_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    log.info("Loaded %d documents", len(docs))

    # -- Build chunks --
    log.info("Chunking documents (chunk_size=%d, overlap=%d)...", CHUNK_SIZE, CHUNK_OVERLAP)
    all_chunks   = []  # list of dicts: {id, text, metadata}

    for doc in tqdm(docs, desc="Chunking"):
        url      = doc.get("url", "")
        title    = doc.get("title", "")
        text     = doc.get("text", "").strip()
        meta     = doc.get("metadata", {})
        source   = doc.get("source", "apnikheti")

        if not text:
            continue

        chunks = _chunk_text(text)
        for i, chunk in enumerate(chunks):
            # Flatten crops list → comma-separated string (matches TNAU schema)
            crops_raw  = meta.get("crops", [])
            crops_str  = ", ".join(str(c) for c in crops_raw) if isinstance(crops_raw, list) else str(crops_raw)

            chunk_meta = {
                "url":         url,
                "title":       title,
                "chunk_index": i,
                "chunk_total": len(chunks),
                "source":      source,
                "category":    meta.get("category", "general"),
                "crops":       crops_str,
                "quality":     meta.get("quality", "rich"),
                "has_images":  "False",
                "word_count":  str(len(chunk.split())),
            }

            all_chunks.append({
                "id":       _chunk_id(url, i),
                "text":     chunk,
                "metadata": chunk_meta,
            })

    log.info("Total chunks: %d", len(all_chunks))

    if args.dry_run:
        log.info("Dry run — printing first 3 chunks:")
        for c in all_chunks[:3]:
            print(f"\n--- {c['id']} ---")
            print(f"URL: {c['metadata']['url']}")
            print(f"Crops: {c['metadata']['crops']}")
            print(f"Text ({len(c['text'].split())} words): {c['text'][:200]}...")
        return

    # -- Load embedding model --
    log.info("Loading embedding model: %s on %s", EMBED_MODEL, EMBED_DEVICE)
    em_kwargs = {"device": EMBED_DEVICE}
    if EMBED_CACHE_DIR:
        em_kwargs["cache_folder"] = EMBED_CACHE_DIR
    embedder = SentenceTransformer(EMBED_MODEL, **em_kwargs)

    # -- Connect to ChromaDB --
    log.info("Connecting to ChromaDB at %s, collection '%s'", CHROMA_PATH, COLLECTION_NAME)
    client     = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(COLLECTION_NAME)
    before     = collection.count()
    log.info("Collection has %d chunks before indexing", before)

    # -- Embed and upsert in batches --
    ids       = [c["id"]       for c in all_chunks]
    texts     = [c["text"]     for c in all_chunks]
    metadatas = [c["metadata"] for c in all_chunks]

    log.info("Embedding and upserting %d chunks (batch_size=%d)...",
             len(all_chunks), args.batch_size)

    for batch_start in tqdm(range(0, len(all_chunks), args.batch_size), desc="Indexing"):
        batch_end   = min(batch_start + args.batch_size, len(all_chunks))
        batch_ids   = ids[batch_start:batch_end]
        batch_texts = texts[batch_start:batch_end]
        batch_meta  = metadatas[batch_start:batch_end]

        embeddings = embedder.encode(
            batch_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=args.batch_size,
        ).tolist()

        collection.upsert(
            ids=batch_ids,
            documents=batch_texts,
            embeddings=embeddings,
            metadatas=batch_meta,
        )

    after = collection.count()
    added = after - before
    log.info("Done. Collection: %d → %d chunks (+%d new/updated)", before, after, added)


if __name__ == "__main__":
    main()
