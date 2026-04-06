"""
rag_server.py — TNAU Agritech RAG Query API
FastAPI backend — retrieves relevant TNAU knowledge chunks from ChromaDB
and exposes a QA pair generation endpoint.

Run:
    uvicorn rag_server:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health
    POST /query               — retrieve top-N chunks with metadata
    POST /query/raw           — retrieve chunks only, no metadata
    POST /qa/generate         — generate QA pairs from retrieved chunks
    POST /qa/generate/batch   — generate QA pairs for a list of queries
    GET  /categories
    GET  /crops

Env vars (all optional):
    CHROMA_PATH         path to ChromaDB directory          (default: chromadb)
    COLLECTION_NAME     ChromaDB collection name            (default: tnau_agri)
    EMBED_MODEL         sentence-transformers model ID      (default: BAAI/bge-large-en-v1.5)
    EMBED_DEVICE        cuda | cpu                          (default: cuda)
    EMBED_CACHE_DIR     local dir for cached model files    (default: HF default cache)
    USE_HYBRID          true | false  — BM25+dense RRF      (default: false)
    RERANKER_MODEL      cross-encoder model ID or ""        (default: "")
    DEFAULT_N_RESULTS   default top-N                       (default: 5)
    MAX_N_RESULTS       hard cap on N                       (default: 20)
"""

import os
import re
import time
import logging
import hashlib
from typing import Optional
from contextlib import asynccontextmanager

import numpy as np
import chromadb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHROMA_PATH     = os.getenv("CHROMA_PATH",       "chromadb")
COLLECTION_NAME = os.getenv("COLLECTION_NAME",    "tnau_agri")
EMBED_MODEL     = os.getenv("EMBED_MODEL",         "BAAI/bge-large-en-v1.5")
EMBED_DEVICE    = os.getenv("EMBED_DEVICE",        "cuda")
EMBED_CACHE_DIR = os.getenv("EMBED_CACHE_DIR",     "")
USE_HYBRID      = os.getenv("USE_HYBRID",          "false").lower() == "true"
RERANKER_MODEL  = os.getenv("RERANKER_MODEL",      "")
DEFAULT_N       = int(os.getenv("DEFAULT_N_RESULTS", "5"))
MAX_N           = int(os.getenv("MAX_N_RESULTS",     "20"))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("rag_server")

# ---------------------------------------------------------------------------
# Valid filter values
# ---------------------------------------------------------------------------

VALID_CATEGORIES = {
    "crop_production", "crop_protection", "nutrient_management", "irrigation",
    "weed_management", "tillage", "harvesting", "cost_economics", "horticulture",
    "organic_farming", "seed", "animal_husbandry", "fisheries", "forestry",
    "post_harvest", "schemes", "export_import", "agro_meteorology", "sericulture",
    "environment", "agri_marketing", "plant_nutrition", "biotechnology",
    "crop_improvement", "general",
}

VALID_CROPS = {
    "rice", "paddy", "wheat", "maize", "cotton", "sugarcane", "groundnut",
    "soybean", "sunflower", "blackgram", "greengram", "redgram", "chickpea",
    "sorghum", "bajra", "ragi", "turmeric", "ginger", "onion", "tomato",
    "brinjal", "chilli", "banana", "mango", "coconut", "cassava", "tapioca",
    "potato", "cumbu", "jowar", "barley", "mustard", "lentil", "pea",
}

# Category-aware question templates for QA pair generation
QA_TEMPLATES = {
    "crop_production":    ["How do you cultivate {crop}?",
                           "What are the agronomic practices for {crop}?",
                           "What is the recommended seed rate for {crop}?"],
    "crop_protection":    ["What are the common pests affecting {crop}?",
                           "How do you manage diseases in {crop}?",
                           "What pesticides are recommended for {crop}?"],
    "nutrient_management":["What fertilizers are recommended for {crop}?",
                           "What is the nutrient schedule for {crop}?",
                           "How do you manage soil nutrition for {crop}?"],
    "irrigation":         ["What is the irrigation schedule for {crop}?",
                           "How much water does {crop} need?",
                           "What irrigation method is best for {crop}?"],
    "harvesting":         ["When should {crop} be harvested?",
                           "What is the harvesting moisture content for {crop}?",
                           "What are the harvesting criteria for {crop}?"],
    "horticulture":       ["How do you grow {crop}?",
                           "What are the cultivation practices for {crop}?",
                           "What spacing is recommended for {crop}?"],
    "schemes":            ["What government schemes are available for {crop} farmers?",
                           "What subsidies are available for {crop} cultivation?",
                           "How can farmers get support for {crop} farming?"],
    "post_harvest":       ["How do you store {crop} after harvest?",
                           "What are the post-harvest handling practices for {crop}?",
                           "How do you process {crop} after harvesting?"],
    "organic_farming":    ["How do you grow {crop} organically?",
                           "What organic inputs are recommended for {crop}?",
                           "How do you manage pests in organic {crop} farming?"],
    "weed_management":    ["How do you manage weeds in {crop}?",
                           "What herbicides are used for {crop}?",
                           "What is the weed control schedule for {crop}?"],
    "_default":           ["What does TNAU recommend about {topic}?",
                           "Explain the agricultural practices related to {topic}.",
                           "What are the key recommendations for {topic}?"],
}

# ---------------------------------------------------------------------------
# App state
# ---------------------------------------------------------------------------

class AppState:
    embedder:        SentenceTransformer = None
    collection:      chromadb.Collection = None
    bm25:            object              = None   # BM25Okapi | None
    bm25_chunk_ids:  list[str]           = None
    reranker:        object              = None   # CrossEncoder | None
    load_progress:   str                 = "starting"

state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Embedding model
    state.load_progress = "loading embedder"
    log.info("Loading embedding model: %s on %s", EMBED_MODEL, EMBED_DEVICE)
    kwargs = {"device": EMBED_DEVICE}
    if EMBED_CACHE_DIR:
        kwargs["cache_folder"] = EMBED_CACHE_DIR
    state.embedder = SentenceTransformer(EMBED_MODEL, **kwargs)

    # 2. ChromaDB
    state.load_progress = "connecting to chromadb"
    log.info("Connecting to ChromaDB at: %s", CHROMA_PATH)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    state.collection = client.get_collection(COLLECTION_NAME)
    log.info("Collection '%s' — %d chunks ready", COLLECTION_NAME, state.collection.count())

    # 3. Optional BM25 index
    if USE_HYBRID:
        state.load_progress = "building bm25 index"
        log.info("Building BM25 index over %d chunks...", state.collection.count())
        try:
            from rank_bm25 import BM25Okapi
            all_data = state.collection.get(include=["documents"])
            state.bm25_chunk_ids = all_data["ids"]
            tokenized = [doc.lower().split() for doc in all_data["documents"]]
            state.bm25 = BM25Okapi(tokenized)
            log.info("BM25 index ready (%d docs)", len(state.bm25_chunk_ids))
        except ImportError:
            log.warning("rank_bm25 not installed — falling back to dense-only. "
                        "Install with: pip install rank-bm25")

    # 4. Optional reranker
    if RERANKER_MODEL:
        state.load_progress = "loading reranker"
        log.info("Loading reranker: %s on %s", RERANKER_MODEL, EMBED_DEVICE)
        try:
            from sentence_transformers import CrossEncoder
            state.reranker = CrossEncoder(RERANKER_MODEL, device=EMBED_DEVICE)
            log.info("Reranker ready")
        except Exception as e:
            log.warning("Failed to load reranker: %s", e)

    state.load_progress = "ready"
    yield

    log.info("rag_server shutting down")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="TNAU Agritech RAG API",
    description="Retrieval + QA pair generation over TNAU agricultural knowledge base.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class QueryFilters(BaseModel):
    category:   Optional[str]  = Field(None, description="e.g. 'crop_protection'")
    crop:       Optional[str]  = Field(None, description="e.g. 'rice'")
    quality:    Optional[str]  = Field(None, description="'rich' | 'medium' | 'nav_only'")
    has_images: Optional[bool] = Field(None)


class QueryRequest(BaseModel):
    query:            str          = Field(..., min_length=3, max_length=500)
    n:                int          = Field(DEFAULT_N, ge=1, le=MAX_N)
    filters:          QueryFilters = Field(default_factory=QueryFilters)
    include_metadata: bool         = Field(True)


class ChunkResult(BaseModel):
    chunk_id:  str
    text:      str
    score:     float
    url:       str
    title:     str
    metadata:  Optional[dict] = None


class QueryResponse(BaseModel):
    query:      str
    n_returned: int
    latency_ms: float
    results:    list[ChunkResult]


class QAPair(BaseModel):
    pair_id:         str
    instruction:     str
    input:           str
    output:          str
    pair_type:       str
    source_chunk_id: str
    source_url:      str
    source_title:    str
    category:        Optional[str]       = None
    crops:           Optional[list[str]] = None
    score:           float


class QAGenerateRequest(BaseModel):
    query:           str          = Field(..., min_length=3, max_length=500)
    n_chunks:        int          = Field(3, ge=1, le=10)
    pairs_per_chunk: int          = Field(2, ge=1, le=5)
    min_score:       float        = Field(0.60, ge=0.0, le=1.0)
    filters:         QueryFilters = Field(default_factory=QueryFilters)


class QAGenerateResponse(BaseModel):
    query:      str
    n_pairs:    int
    latency_ms: float
    pairs:      list[QAPair]


class QABatchRequest(BaseModel):
    queries:         list[str]    = Field(..., min_length=1)
    n_chunks:        int          = Field(3, ge=1, le=10)
    pairs_per_chunk: int          = Field(2, ge=1, le=5)
    min_score:       float        = Field(0.60, ge=0.0, le=1.0)
    filters:         QueryFilters = Field(default_factory=QueryFilters)


class QABatchResponse(BaseModel):
    total_queries: int
    total_pairs:   int
    latency_ms:    float
    pairs:         list[QAPair]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r'\b\w+\b')

def _crop_matches(crop_needle: str, crops_meta: str) -> bool:
    """Whole-word crop match against a comma-separated crops metadata string."""
    if not crops_meta:
        return False
    crops_list = [c.strip().lower() for c in crops_meta.split(",")]
    return crop_needle in crops_list


def build_where(filters: QueryFilters) -> Optional[dict]:
    clauses = []

    if filters.category:
        if filters.category not in VALID_CATEGORIES:
            raise HTTPException(422, f"Unknown category '{filters.category}'. "
                                     f"Valid: {sorted(VALID_CATEGORIES)}")
        clauses.append({"category": {"$eq": filters.category}})

    if filters.crop:
        crop = filters.crop.lower()
        if crop not in VALID_CROPS:
            raise HTTPException(422, f"Unknown crop '{crop}'. "
                                     f"Valid: {sorted(VALID_CROPS)}")

    if filters.quality:
        if filters.quality not in ("rich", "medium", "nav_only"):
            raise HTTPException(422, "quality must be 'rich', 'medium', or 'nav_only'")
        clauses.append({"quality": {"$eq": filters.quality}})

    if filters.has_images is not None:
        clauses.append({"has_images": {"$eq": "True" if filters.has_images else "False"}})

    if not clauses:    return None
    if len(clauses) == 1: return clauses[0]
    return {"$and": clauses}


def _strip_caption_prefix(text: str) -> str:
    """Remove 'Images: ...' caption block and leading breadcrumb lines."""
    if text.startswith("Images:"):
        parts = text.split("\n\n", 1)
        text = parts[1].strip() if len(parts) > 1 else text
    lines = text.split("\n")
    while lines:
        line  = lines[0].strip()
        words = line.split()
        if (len(line) <= 120 and len(words) <= 15
                and not any(c in line for c in [".", "?", "!"]) and line):
            lines.pop(0)
        else:
            break
    return "\n".join(lines).strip()


def _make_pair_id(chunk_id: str, instruction: str) -> str:
    return hashlib.md5(f"{chunk_id}::{instruction}".encode()).hexdigest()[:16]


def _pick_templates(category: Optional[str], crops: list[str], n: int, topic: str) -> list[str]:
    templates = QA_TEMPLATES.get(category, QA_TEMPLATES["_default"])
    crop_word = crops[0] if crops else topic
    questions = []
    for tmpl in templates[:n]:
        if "{crop}" in tmpl:
            questions.append(tmpl.format(crop=crop_word))
        else:
            questions.append(tmpl.format(topic=topic))
    while len(questions) < n:
        q = QA_TEMPLATES["_default"][len(questions) % len(QA_TEMPLATES["_default"])]
        questions.append(q.format(topic=crop_word))
    return questions[:n]


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def _embed(text: str) -> list[float]:
    return state.embedder.encode(
        text, normalize_embeddings=True, show_progress_bar=False
    ).tolist()


def _apply_post_filters(
    chunk_id: str, text: str, meta: dict, filters: QueryFilters
) -> bool:
    """Return False if this chunk should be excluded by post-filters."""
    if filters.crop and not _crop_matches(filters.crop.lower(), meta.get("crops", "")):
        return False
    if filters.has_images is not None:
        has_img = meta.get("has_images") == "True"
        if has_img != filters.has_images:
            return False
    return True


def _rerank(query: str, results: list[dict]) -> list[dict]:
    """Re-score and sort results using cross-encoder if loaded."""
    if not state.reranker or not results:
        return results
    pairs  = [(query, r["text"][:512]) for r in results]
    scores = state.reranker.predict(pairs)
    for r, s in zip(results, scores):
        r["score"] = float(s)
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def _retrieve_dense(
    query: str, n: int, filters: QueryFilters, include_metadata: bool
) -> list[dict]:
    """Standard single-vector ChromaDB retrieval."""
    embedding = _embed(query)
    where     = build_where(filters)
    fetch_n   = min(n * 10, 200) if filters.crop else min(n * 4, 80)

    kwargs = dict(
        query_embeddings=[embedding],
        n_results=fetch_n,
        include=["documents", "metadatas", "distances"],
    )
    if where:
        kwargs["where"] = where

    raw     = state.collection.query(**kwargs)
    results = []
    seen_urls: set[str] = set()

    for chunk_id, text, meta, dist in zip(
        raw["ids"][0], raw["documents"][0],
        raw["metadatas"][0], raw["distances"][0],
    ):
        url = meta.get("url", "")
        if url in seen_urls:
            continue
        if not _apply_post_filters(chunk_id, text, meta, filters):
            continue
        clean = _strip_caption_prefix(text)
        if len(clean) < 30:
            continue
        seen_urls.add(url)
        results.append({
            "chunk_id": chunk_id,
            "text":     clean,
            "score":    round(1.0 - dist, 4),
            "url":      url,
            "title":    meta.get("title", ""),
            "metadata": meta if include_metadata else None,
        })

    return results[:n]


def _retrieve_hybrid(
    query: str, n: int, filters: QueryFilters, include_metadata: bool
) -> list[dict]:
    """BM25 + dense retrieval fused with Reciprocal Rank Fusion."""
    CANDIDATES = 60
    K_RRF      = 60   # RRF constant

    embedding = _embed(query)
    where     = build_where(filters)

    # -- Dense top-CANDIDATES --
    dense_kwargs = dict(
        query_embeddings=[embedding],
        n_results=CANDIDATES,
        include=["metadatas", "distances"],
    )
    if where:
        dense_kwargs["where"] = where
    dense_raw    = state.collection.query(**dense_kwargs)
    dense_ids    = dense_raw["ids"][0]

    # -- BM25 top-CANDIDATES --
    tokens      = query.lower().split()
    bm25_scores = state.bm25.get_scores(tokens)
    top_indices = np.argsort(bm25_scores)[::-1][:CANDIDATES]
    bm25_ids    = [state.bm25_chunk_ids[i] for i in top_indices]

    # -- RRF fusion --
    rrf: dict[str, float] = {}
    for rank, cid in enumerate(dense_ids):
        rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (K_RRF + rank + 1)
    for rank, cid in enumerate(bm25_ids):
        rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (K_RRF + rank + 1)

    merged_ids = sorted(rrf, key=rrf.__getitem__, reverse=True)[:CANDIDATES]

    # -- Fetch full data for merged candidates --
    got       = state.collection.get(ids=merged_ids, include=["documents", "metadatas"])
    id_to_doc = {cid: (doc, meta) for cid, doc, meta in
                 zip(got["ids"], got["documents"], got["metadatas"])}

    results   = []
    seen_urls: set[str] = set()

    for cid in merged_ids:
        if cid not in id_to_doc:
            continue
        text, meta = id_to_doc[cid]
        url = meta.get("url", "")

        # Apply all post-filters (category, quality, has_images, crop)
        if filters.category and meta.get("category") != filters.category:
            continue
        if filters.quality and meta.get("quality") != filters.quality:
            continue
        if not _apply_post_filters(cid, text, meta, filters):
            continue
        if url in seen_urls:
            continue

        clean = _strip_caption_prefix(text)
        if len(clean) < 30:
            continue

        seen_urls.add(url)
        results.append({
            "chunk_id": cid,
            "text":     clean,
            "score":    round(rrf[cid], 6),
            "url":      url,
            "title":    meta.get("title", ""),
            "metadata": meta if include_metadata else None,
        })

    return results[:n]


def _retrieve_chunks(
    query: str, n: int, filters: QueryFilters, include_metadata: bool = True
) -> "QueryResponse":
    t0 = time.perf_counter()

    if USE_HYBRID and state.bm25 is not None:
        results = _retrieve_hybrid(query, n, filters, include_metadata)
    else:
        results = _retrieve_dense(query, n, filters, include_metadata)

    # Optional reranking (after dedup/filter, before trimming)
    results = _rerank(query, results)
    results = results[:n]

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    mode = "hybrid+rerank" if (USE_HYBRID and state.reranker) else \
           "hybrid" if USE_HYBRID else \
           "dense+rerank" if state.reranker else "dense"
    log.info("retrieve [%s] '%s' n=%d filters=%s %.1fms returned=%d top=%.4f",
             mode, query[:60], n, filters.model_dump(exclude_none=True),
             latency_ms, len(results), results[0]["score"] if results else 0.0)

    return QueryResponse(
        query=query,
        n_returned=len(results),
        latency_ms=latency_ms,
        results=[ChunkResult(**r) for r in results],
    )


# ---------------------------------------------------------------------------
# QA Generation helpers
# ---------------------------------------------------------------------------

def _generate_pairs_from_chunks(
    query: str,
    chunks: list[dict],
    pairs_per_chunk: int,
    min_score: float,
) -> list[QAPair]:
    pairs: list[QAPair] = []
    seen_urls: set[str] = set()

    for chunk in chunks:
        if chunk["score"] < min_score:
            continue
        url = chunk.get("url", "")
        if url in seen_urls:
            continue
        seen_urls.add(url)

        meta      = chunk.get("metadata") or {}
        category  = meta.get("category")
        crops_str = meta.get("crops", "")
        crops     = [c.strip() for c in crops_str.split(",") if c.strip()] if crops_str else []
        topic     = crops[0] if crops else query.split()[-1]

        clean_text = _strip_caption_prefix(chunk["text"])
        if len(clean_text) < 30:
            continue

        questions = _pick_templates(category, crops, pairs_per_chunk, topic)

        for i, question in enumerate(questions):
            pair_type = "direct" if i % 2 == 0 else "context"
            chunk_id  = chunk.get("chunk_id", "")
            title     = chunk.get("title", "")
            score     = chunk["score"]

            if pair_type == "direct":
                pairs.append(QAPair(
                    pair_id=_make_pair_id(chunk_id, question),
                    instruction=question,
                    input="",
                    output=clean_text,
                    pair_type="direct",
                    source_chunk_id=chunk_id,
                    source_url=url,
                    source_title=title,
                    category=category,
                    crops=crops if crops else None,
                    score=score,
                ))
            else:
                extract_q = f"Based on the following agricultural information, answer: {question}"
                pairs.append(QAPair(
                    pair_id=_make_pair_id(chunk_id, extract_q),
                    instruction=extract_q,
                    input=clean_text,
                    output=f"According to TNAU recommendations: {clean_text[:500].strip()}",
                    pair_type="context",
                    source_chunk_id=chunk_id,
                    source_url=url,
                    source_title=title,
                    category=category,
                    crops=crops if crops else None,
                    score=score,
                ))
    return pairs


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
def health():
    ready = state.collection is not None and state.embedder is not None
    return {
        "status":        "ok" if state.load_progress == "ready" else state.load_progress,
        "collection":    COLLECTION_NAME,
        "chunk_count":   state.collection.count() if ready else None,
        "embed_model":   EMBED_MODEL,
        "device":        EMBED_DEVICE,
        "hybrid":        USE_HYBRID and state.bm25 is not None,
        "reranker":      RERANKER_MODEL if state.reranker else "",
        "load_progress": state.load_progress,
    }


@app.get("/categories", tags=["Metadata"])
def list_categories():
    return {"categories": sorted(VALID_CATEGORIES)}


@app.get("/crops", tags=["Metadata"])
def list_crops():
    return {"crops": sorted(VALID_CROPS)}


@app.post("/query", response_model=QueryResponse, tags=["Retrieval"])
def query(req: QueryRequest):
    """Retrieve the top-N most relevant TNAU chunks for a query."""
    if state.collection is None:
        raise HTTPException(503, "Index not yet loaded")
    return _retrieve_chunks(req.query, req.n, req.filters, req.include_metadata)


@app.post("/query/raw", response_model=QueryResponse, tags=["Retrieval"])
def query_raw(req: QueryRequest):
    """Same as /query but strips metadata — lightweight for LLM generation."""
    if state.collection is None:
        raise HTTPException(503, "Index not yet loaded")
    return _retrieve_chunks(req.query, req.n, req.filters, include_metadata=False)


@app.post("/qa/generate", response_model=QAGenerateResponse, tags=["QA Generation"])
def qa_generate(req: QAGenerateRequest):
    """
    Retrieve chunks for a query and generate Alpaca-format QA pairs.
    Questions are category-aware via templates. Fast — no LLM call.
    """
    if state.collection is None:
        raise HTTPException(503, "Index not yet loaded")

    t0  = time.perf_counter()
    res = _retrieve_chunks(req.query, req.n_chunks, req.filters, include_metadata=True)
    chunks = [
        {"chunk_id": r.chunk_id, "text": r.text, "score": r.score,
         "url": r.url, "title": r.title, "metadata": r.metadata}
        for r in res.results
    ]
    pairs = _generate_pairs_from_chunks(req.query, chunks, req.pairs_per_chunk, req.min_score)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    log.info("qa_generate '%s' → %d pairs in %.1fms", req.query[:60], len(pairs), latency_ms)
    return QAGenerateResponse(query=req.query, n_pairs=len(pairs),
                               latency_ms=latency_ms, pairs=pairs)


@app.post("/qa/generate/batch", response_model=QABatchResponse, tags=["QA Generation"])
def qa_generate_batch(req: QABatchRequest):
    """
    Generate QA pairs for a list of topic queries in one call.
    Pairs are deduplicated by pair_id across all queries.
    """
    if state.collection is None:
        raise HTTPException(503, "Index not yet loaded")
    if len(req.queries) > 50:
        raise HTTPException(422, "Maximum 50 queries per batch")

    t0        = time.perf_counter()
    all_pairs: dict[str, QAPair] = {}

    for q in req.queries:
        res = _retrieve_chunks(q, req.n_chunks, req.filters, include_metadata=True)
        chunks = [
            {"chunk_id": r.chunk_id, "text": r.text, "score": r.score,
             "url": r.url, "title": r.title, "metadata": r.metadata}
            for r in res.results
        ]
        pairs = _generate_pairs_from_chunks(q, chunks, req.pairs_per_chunk, req.min_score)
        for p in pairs:
            all_pairs[p.pair_id] = p

    unique_pairs = list(all_pairs.values())
    latency_ms   = round((time.perf_counter() - t0) * 1000, 1)

    log.info("qa_batch %d queries → %d unique pairs in %.1fms",
             len(req.queries), len(unique_pairs), latency_ms)
    return QABatchResponse(
        total_queries=len(req.queries),
        total_pairs=len(unique_pairs),
        latency_ms=latency_ms,
        pairs=unique_pairs,
    )
