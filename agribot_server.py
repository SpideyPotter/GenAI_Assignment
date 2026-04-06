"""
agribot_server.py — AgriBot RAG Inference Server
FastAPI backend that loads the fine-tuned AgriBot (LLaMA-3.1-8B + QLoRA)
and answers questions grounded in ChromaDB-retrieved TNAU chunks.

Run:
    uvicorn agribot_server:app --host 0.0.0.0 --port 8001

Endpoints:
    GET  /health
    POST /agribot/answer         — RAG answer with SSE streaming
    POST /agribot/answer/batch   — RAG answers (blocking, max 20)
    POST /qa/generate            — Alpaca QA pairs (template or LLM-based)
    POST /qa/generate/batch      — Batch QA generation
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
    BASE_MODEL          HF model ID for LLaMA base          (default: meta-llama/Meta-Llama-3.1-8B-Instruct)
    ADAPTER_PATH        path to QLoRA adapters              (default: agribot_llama3/final)
    LOAD_IN_4BIT        true | false                        (default: true)
    MAX_NEW_TOKENS      max tokens to generate              (default: 512)
    TEMPERATURE         sampling temperature                (default: 0.3)
    DEFAULT_N_RESULTS   default top-N chunks                (default: 5)
    MAX_N_RESULTS       hard cap on N                       (default: 10)
"""

import os
import re
import time
import json
import logging
import asyncio
import hashlib
from typing import Optional
from contextlib import asynccontextmanager
from threading import Thread

import numpy as np
import chromadb
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)
from peft import PeftModel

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
BASE_MODEL      = os.getenv("BASE_MODEL",          "meta-llama/Meta-Llama-3.1-8B-Instruct")
ADAPTER_PATH    = os.getenv("ADAPTER_PATH",        "agribot_llama3/final")
LOAD_IN_4BIT    = os.getenv("LOAD_IN_4BIT",        "true").lower() == "true"
DEFAULT_N       = int(os.getenv("DEFAULT_N_RESULTS", "5"))
MAX_N           = int(os.getenv("MAX_N_RESULTS",     "10"))
MAX_NEW_TOKENS  = int(os.getenv("MAX_NEW_TOKENS",    "512"))
TEMPERATURE     = float(os.getenv("TEMPERATURE",     "0.3"))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("agribot_server")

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

# QA pair generation templates (category-aware)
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

# System prompt (matches QLoRA training format)
SYSTEM_PROMPT = (
    "You are AgriBot, an expert agricultural assistant trained on TNAU "
    "(Tamil Nadu Agricultural University) recommendations. "
    "Answer the farmer's question using ONLY the context provided. "
    "Be concise, practical, and specific. Cite crop names and quantities where available. "
    "If the context does not contain enough information, say so clearly — do not fabricate."
)

# Prompt used when generating QA pairs with the LLM
QA_GEN_SYSTEM = (
    "You are an agricultural training data generator. "
    "Given a text excerpt from TNAU recommendations, generate precise question-answer pairs. "
    "Return ONLY a JSON array with no extra text."
)

# ---------------------------------------------------------------------------
# App state
# ---------------------------------------------------------------------------

class AppState:
    embedder:       SentenceTransformer   = None
    collection:     chromadb.Collection   = None
    bm25:           object                = None
    bm25_chunk_ids: list[str]             = None
    reranker:       object                = None
    tokenizer:      AutoTokenizer         = None
    model:          AutoModelForCausalLM  = None
    device:         str                   = "cuda"
    gen_semaphore:  asyncio.Semaphore     = None
    ready:          bool                  = False
    load_progress:  str                   = "starting"

state = AppState()


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Embedding model
    state.load_progress = "loading embedder"
    log.info("Loading embedding model: %s on %s", EMBED_MODEL, EMBED_DEVICE)
    em_kwargs = {"device": EMBED_DEVICE}
    if EMBED_CACHE_DIR:
        em_kwargs["cache_folder"] = EMBED_CACHE_DIR
    state.embedder = SentenceTransformer(EMBED_MODEL, **em_kwargs)

    # 2. ChromaDB
    state.load_progress = "connecting to chromadb"
    log.info("Connecting to ChromaDB at: %s", CHROMA_PATH)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    state.collection = client.get_collection(COLLECTION_NAME)
    log.info("Collection '%s' — %d chunks", COLLECTION_NAME, state.collection.count())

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
            log.warning("rank_bm25 not installed — hybrid disabled. pip install rank-bm25")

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

    # 5. Tokenizer
    state.load_progress = "loading tokenizer"
    log.info("Loading tokenizer: %s", BASE_MODEL)
    state.tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, use_fast=True, trust_remote_code=True,
        cache_dir=EMBED_CACHE_DIR or None,
    )
    if state.tokenizer.pad_token is None:
        state.tokenizer.pad_token = state.tokenizer.eos_token

    # 6. Base model
    state.load_progress = "loading base model"
    log.info("Loading base model (4bit=%s)...", LOAD_IN_4BIT)
    bnb_config = None
    if LOAD_IN_4BIT:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if not LOAD_IN_4BIT else None,
        trust_remote_code=True,
        cache_dir=EMBED_CACHE_DIR or None,
    )

    # 7. QLoRA adapters
    state.load_progress = "loading qlora adapters"
    log.info("Loading QLoRA adapters from: %s", ADAPTER_PATH)
    state.model = PeftModel.from_pretrained(base, ADAPTER_PATH)
    state.model.eval()
    state.device = next(state.model.parameters()).device.type
    log.info("AgriBot ready on device: %s", state.device)

    # 8. Generation semaphore (serialises GPU inference)
    state.gen_semaphore = asyncio.Semaphore(1)

    state.ready         = True
    state.load_progress = "ready"
    yield

    log.info("agribot_server shutting down")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="AgriBot RAG Inference API",
    description="Fine-tuned LLaMA-3.1-8B + QLoRA grounded in TNAU ChromaDB.",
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
    category: Optional[str] = None
    crop:     Optional[str] = None
    quality:  Optional[str] = None

class AnswerRequest(BaseModel):
    query:       str          = Field(..., min_length=3, max_length=500)
    n_chunks:    int          = Field(DEFAULT_N, ge=1, le=MAX_N)
    filters:     QueryFilters = Field(default_factory=QueryFilters)
    max_tokens:  int          = Field(MAX_NEW_TOKENS, ge=64, le=1024)
    temperature: float        = Field(TEMPERATURE, ge=0.0, le=1.5)
    stream:      bool         = Field(True)

class BatchAnswerRequest(BaseModel):
    questions:   list[str]    = Field(..., min_length=1)
    n_chunks:    int          = Field(DEFAULT_N, ge=1, le=MAX_N)
    filters:     QueryFilters = Field(default_factory=QueryFilters)
    max_tokens:  int          = Field(MAX_NEW_TOKENS, ge=64, le=1024)
    temperature: float        = Field(TEMPERATURE, ge=0.0, le=1.5)

class AnswerResult(BaseModel):
    question:   str
    answer:     str
    sources:    list[dict]
    latency_ms: float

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
    use_llm:         bool         = Field(False,
                        description="Use the fine-tuned model to write QA answers "
                                    "instead of copying chunk text directly.")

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
    use_llm:         bool         = Field(False)

class QABatchResponse(BaseModel):
    total_queries: int
    total_pairs:   int
    latency_ms:    float
    pairs:         list[QAPair]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _crop_matches(crop_needle: str, crops_meta: str) -> bool:
    """Whole-word crop match against a comma-separated crops metadata string."""
    if not crops_meta:
        return False
    crops_list = [c.strip().lower() for c in crops_meta.split(",")]
    return crop_needle in crops_list


def _build_where(filters: QueryFilters) -> Optional[dict]:
    clauses = []
    if filters.category:
        if filters.category not in VALID_CATEGORIES:
            raise HTTPException(422, f"Unknown category '{filters.category}'. "
                                     f"Valid: {sorted(VALID_CATEGORIES)}")
        clauses.append({"category": {"$eq": filters.category}})
    if filters.crop and filters.crop.lower() not in VALID_CROPS:
        raise HTTPException(422, f"Unknown crop '{filters.crop}'. "
                                 f"Valid: {sorted(VALID_CROPS)}")
    if filters.quality:
        if filters.quality not in ("rich", "medium", "nav_only"):
            raise HTTPException(422, "quality must be 'rich', 'medium', or 'nav_only'")
        clauses.append({"quality": {"$eq": filters.quality}})
    if not clauses:    return None
    if len(clauses) == 1: return clauses[0]
    return {"$and": clauses}


def _strip_caption_prefix(text: str) -> str:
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


def _apply_post_filters(meta: dict, filters: QueryFilters) -> bool:
    if filters.crop and not _crop_matches(filters.crop.lower(), meta.get("crops", "")):
        return False
    return True


def _rerank(query: str, results: list[dict]) -> list[dict]:
    if not state.reranker or not results:
        return results
    pairs  = [(query, r["text"][:512]) for r in results]
    scores = state.reranker.predict(pairs)
    for r, s in zip(results, scores):
        r["score"] = float(s)
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def _retrieve_dense_raw(
    query: str, fetch_n: int, where: Optional[dict], filters: QueryFilters
) -> list[dict]:
    embedding = _embed(query)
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
        if not _apply_post_filters(meta, filters):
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
            "metadata": meta,
        })
    return results


def _retrieve_hybrid_raw(
    query: str, fetch_n: int, where: Optional[dict], filters: QueryFilters
) -> list[dict]:
    CANDIDATES = 60
    K_RRF      = 60

    embedding = _embed(query)

    dense_kwargs = dict(
        query_embeddings=[embedding],
        n_results=CANDIDATES,
        include=["metadatas", "distances"],
    )
    if where:
        dense_kwargs["where"] = where
    dense_raw = state.collection.query(**dense_kwargs)
    dense_ids = dense_raw["ids"][0]

    tokens      = query.lower().split()
    bm25_scores = state.bm25.get_scores(tokens)
    top_indices = np.argsort(bm25_scores)[::-1][:CANDIDATES]
    bm25_ids    = [state.bm25_chunk_ids[i] for i in top_indices]

    rrf: dict[str, float] = {}
    for rank, cid in enumerate(dense_ids):
        rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (K_RRF + rank + 1)
    for rank, cid in enumerate(bm25_ids):
        rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (K_RRF + rank + 1)

    merged_ids = sorted(rrf, key=rrf.__getitem__, reverse=True)[:CANDIDATES]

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

        if filters.category and meta.get("category") != filters.category:
            continue
        if filters.quality and meta.get("quality") != filters.quality:
            continue
        if not _apply_post_filters(meta, filters):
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
            "metadata": meta,
        })
    return results


def _retrieve(query: str, n: int, filters: QueryFilters) -> tuple[list[dict], list[dict]]:
    """Returns (chunks_for_prompt, sources_for_response)."""
    where   = _build_where(filters)
    fetch_n = min(n * 10, 200) if filters.crop else min(n * 4, 80)

    if USE_HYBRID and state.bm25 is not None:
        raw = _retrieve_hybrid_raw(query, fetch_n, where, filters)
    else:
        raw = _retrieve_dense_raw(query, fetch_n, where, filters)

    raw = _rerank(query, raw)
    raw = raw[:n]

    log.info("retrieve '%s' → %d chunks (top score %.4f)",
             query[:60], len(raw), raw[0]["score"] if raw else 0.0)

    chunks  = [{"title": r["title"], "url": r["url"], "text": r["text"]} for r in raw]
    sources = [{"title": r["title"], "url": r["url"], "score": r["score"],
                "category": r["metadata"].get("category", ""),
                "crops":    r["metadata"].get("crops", "")} for r in raw]
    return chunks, sources


def _retrieve_for_qa(query: str, n: int, filters: QueryFilters) -> list[dict]:
    """Same pipeline as _retrieve but returns full dicts for QA generation."""
    where   = _build_where(filters)
    fetch_n = min(n * 10, 200) if filters.crop else min(n * 4, 80)

    if USE_HYBRID and state.bm25 is not None:
        raw = _retrieve_hybrid_raw(query, fetch_n, where, filters)
    else:
        raw = _retrieve_dense_raw(query, fetch_n, where, filters)

    raw = _rerank(query, raw)
    return raw[:n]


# ---------------------------------------------------------------------------
# QA Generation helpers
# ---------------------------------------------------------------------------

def _generate_qa_with_llm(chunk_text: str, n: int, topic: str) -> list[dict]:
    """
    Use the fine-tuned model to generate n QA pairs from chunk_text.
    Returns list of {'question': ..., 'answer': ...}.
    Falls back to empty list if JSON parsing fails.
    """
    messages = [
        {"role": "system", "content": QA_GEN_SYSTEM},
        {"role": "user",   "content": (
            f"Generate {n} question-answer pairs about {topic} from this agricultural text.\n\n"
            f"Text:\n{chunk_text[:800]}\n\n"
            f'Return ONLY a JSON array: [{{"question": "...", "answer": "..."}}]'
        )},
    ]
    try:
        prompt = state.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        prompt = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{QA_GEN_SYSTEM}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n"
            f"Generate {n} QA pairs about {topic}:\n{chunk_text[:800]}\n\n"
            f'JSON: [{{"question": "...", "answer": "..."}}]<|eot_id|>'
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )

    raw = _generate_blocking(prompt, max_tokens=512, temperature=0.4)
    try:
        start = raw.find("[")
        end   = raw.rfind("]") + 1
        if start >= 0 and end > start:
            parsed = json.loads(raw[start:end])
            return [p for p in parsed if "question" in p and "answer" in p]
    except (json.JSONDecodeError, ValueError):
        pass
    return []


def _generate_pairs_from_chunks(
    query: str,
    chunks: list[dict],
    pairs_per_chunk: int,
    min_score: float,
    use_llm: bool = False,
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
        chunk_id  = chunk.get("chunk_id", "")
        title     = chunk.get("title", "")
        score     = chunk["score"]

        clean_text = _strip_caption_prefix(chunk["text"])
        if len(clean_text) < 30:
            continue

        if use_llm:
            # LLM-generated QA pairs
            llm_pairs = _generate_qa_with_llm(clean_text, pairs_per_chunk, topic)
            for lp in llm_pairs[:pairs_per_chunk]:
                q = lp["question"]
                a = lp["answer"]
                pairs.append(QAPair(
                    pair_id=_make_pair_id(chunk_id, q),
                    instruction=q,
                    input="",
                    output=a,
                    pair_type="llm_direct",
                    source_chunk_id=chunk_id,
                    source_url=url,
                    source_title=title,
                    category=category,
                    crops=crops if crops else None,
                    score=score,
                ))
            # Fall back to template if LLM returned nothing
            if not llm_pairs:
                use_llm = False  # fall through to template for this chunk

        if not use_llm:
            questions = _pick_templates(category, crops, pairs_per_chunk, topic)
            for i, question in enumerate(questions):
                pair_type = "direct" if i % 2 == 0 else "context"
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
# Prompt builder
# ---------------------------------------------------------------------------

def _build_prompt(query: str, chunks: list[dict]) -> str:
    context_parts = []
    for i, c in enumerate(chunks, 1):
        context_parts.append(f"[Source {i}] {c['title']}\n{c['text'][:800]}")
    context = "\n\n---\n\n".join(context_parts)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ]
    try:
        return state.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{SYSTEM_PROMPT}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n"
            f"Context:\n{context}\n\nQuestion: {query}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _generate_blocking(prompt: str, max_tokens: int, temperature: float) -> str:
    inputs = state.tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=4096,
    ).to(state.model.device)

    with torch.no_grad():
        output_ids = state.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=max(temperature, 1e-4),
            do_sample=temperature > 0.01,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=state.tokenizer.eos_token_id,
            eos_token_id=state.tokenizer.eos_token_id,
        )

    new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    return state.tokenizer.decode(new_ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
def health():
    return {
        "status":        "ok" if state.ready else state.load_progress,
        "model":         ADAPTER_PATH,
        "base_model":    BASE_MODEL,
        "chunk_count":   state.collection.count() if state.collection else None,
        "device":        state.device if state.ready else None,
        "4bit":          LOAD_IN_4BIT,
        "hybrid":        USE_HYBRID and state.bm25 is not None,
        "reranker":      RERANKER_MODEL if state.reranker else "",
        "load_progress": state.load_progress,
    }


@app.get("/categories", tags=["Metadata"])
def categories():
    return {"categories": sorted(VALID_CATEGORIES)}


@app.get("/crops", tags=["Metadata"])
def crops():
    return {"crops": sorted(VALID_CROPS)}


@app.post("/agribot/answer", tags=["Inference"])
async def agribot_answer(req: AnswerRequest):
    """
    Retrieve TNAU chunks and generate a grounded answer.
    Streams tokens via SSE when stream=true (default).
    Concurrent requests are serialised via an asyncio semaphore.
    """
    if not state.ready:
        raise HTTPException(503, detail={"error": "AgriBot not yet loaded",
                                         "progress": state.load_progress})

    t0 = time.perf_counter()
    chunks, sources = _retrieve(req.query, req.n_chunks, req.filters)

    if not chunks:
        if req.stream:
            async def no_chunks():
                yield "data: " + json.dumps({
                    "type": "error",
                    "text": "No relevant TNAU chunks found for this query.",
                }) + "\n\n"
            return StreamingResponse(no_chunks(), media_type="text/event-stream")
        return AnswerResult(question=req.query, answer="No relevant chunks found.",
                            sources=[], latency_ms=0)

    prompt = _build_prompt(req.query, chunks)

    if req.stream:
        async def stream_tokens():
            yield "data: " + json.dumps({"type": "sources", "sources": sources}) + "\n\n"

            streamer = TextIteratorStreamer(
                state.tokenizer, skip_prompt=True, skip_special_tokens=True,
            )
            inputs = state.tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=4096,
            ).to(state.model.device)
            gen_kwargs = dict(
                **inputs,
                max_new_tokens=req.max_tokens,
                temperature=max(req.temperature, 1e-4),
                do_sample=req.temperature > 0.01,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=state.tokenizer.eos_token_id,
                eos_token_id=state.tokenizer.eos_token_id,
                streamer=streamer,
            )

            async with state.gen_semaphore:
                thread = Thread(target=state.model.generate, kwargs=gen_kwargs)
                thread.start()
                try:
                    for token_text in streamer:
                        if token_text:
                            yield "data: " + json.dumps({"type": "token",
                                                          "text": token_text}) + "\n\n"
                        await asyncio.sleep(0)
                finally:
                    thread.join()

            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            yield "data: " + json.dumps({"type": "done", "latency_ms": latency_ms}) + "\n\n"

        return StreamingResponse(
            stream_tokens(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    else:
        async with state.gen_semaphore:
            answer = await asyncio.get_event_loop().run_in_executor(
                None, _generate_blocking, prompt, req.max_tokens, req.temperature
            )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        log.info("answer '%s' → %d chars in %.1fms", req.query[:60], len(answer), latency_ms)
        return AnswerResult(question=req.query, answer=answer,
                            sources=sources, latency_ms=latency_ms)


@app.post("/qa/generate", response_model=QAGenerateResponse, tags=["QA Generation"])
async def qa_generate(req: QAGenerateRequest):
    """
    Retrieve chunks and generate Alpaca-format QA pairs.
    Set use_llm=true to have AgriBot write the answers (slower but higher quality).
    """
    if state.collection is None:
        raise HTTPException(503, "Index not yet loaded")
    if req.use_llm and not state.ready:
        raise HTTPException(503, "LLM not loaded — cannot use use_llm=true")

    t0     = time.perf_counter()
    chunks = _retrieve_for_qa(req.query, req.n_chunks, req.filters)

    if req.use_llm:
        async with state.gen_semaphore:
            pairs = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: _generate_pairs_from_chunks(
                    req.query, chunks, req.pairs_per_chunk, req.min_score, use_llm=True
                ),
            )
    else:
        pairs = _generate_pairs_from_chunks(
            req.query, chunks, req.pairs_per_chunk, req.min_score, use_llm=False
        )

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    log.info("qa_generate [llm=%s] '%s' → %d pairs in %.1fms",
             req.use_llm, req.query[:60], len(pairs), latency_ms)
    return QAGenerateResponse(query=req.query, n_pairs=len(pairs),
                               latency_ms=latency_ms, pairs=pairs)


@app.post("/qa/generate/batch", response_model=QABatchResponse, tags=["QA Generation"])
async def qa_generate_batch(req: QABatchRequest):
    """
    Generate QA pairs for a list of queries. Deduplicated by pair_id.
    Max 50 queries. Set use_llm=true for LLM-quality answers.
    """
    if state.collection is None:
        raise HTTPException(503, "Index not yet loaded")
    if len(req.queries) > 50:
        raise HTTPException(422, "Maximum 50 queries per batch")
    if req.use_llm and not state.ready:
        raise HTTPException(503, "LLM not loaded — cannot use use_llm=true")

    t0        = time.perf_counter()
    all_pairs: dict[str, QAPair] = {}

    for q in req.queries:
        chunks = _retrieve_for_qa(q, req.n_chunks, req.filters)
        if req.use_llm:
            async with state.gen_semaphore:
                pairs = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda q=q, c=chunks: _generate_pairs_from_chunks(
                        q, c, req.pairs_per_chunk, req.min_score, use_llm=True
                    ),
                )
        else:
            pairs = _generate_pairs_from_chunks(
                q, chunks, req.pairs_per_chunk, req.min_score, use_llm=False
            )
        for p in pairs:
            all_pairs[p.pair_id] = p

    unique_pairs = list(all_pairs.values())
    latency_ms   = round((time.perf_counter() - t0) * 1000, 1)
    log.info("qa_batch [llm=%s] %d queries → %d unique pairs in %.1fms",
             req.use_llm, len(req.queries), len(unique_pairs), latency_ms)
    return QABatchResponse(
        total_queries=len(req.queries),
        total_pairs=len(unique_pairs),
        latency_ms=latency_ms,
        pairs=unique_pairs,
    )


@app.post("/agribot/answer/batch", response_model=list[AnswerResult], tags=["Inference"])
async def agribot_answer_batch(req: BatchAnswerRequest):
    """Answer a list of questions sequentially. Max 20 per call."""
    if not state.ready:
        raise HTTPException(503, "AgriBot not yet loaded")
    if len(req.questions) > 20:
        raise HTTPException(422, "Maximum 20 questions per batch")

    results = []
    for q in req.questions:
        t0              = time.perf_counter()
        chunks, sources = _retrieve(q, req.n_chunks, req.filters)
        if not chunks:
            results.append(AnswerResult(question=q, answer="No relevant chunks found.",
                                        sources=[], latency_ms=0))
            continue
        prompt = _build_prompt(q, chunks)
        async with state.gen_semaphore:
            answer = await asyncio.get_event_loop().run_in_executor(
                None, _generate_blocking, prompt, req.max_tokens, req.temperature
            )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        results.append(AnswerResult(question=q, answer=answer,
                                    sources=sources, latency_ms=latency_ms))
        log.info("batch q='%s' → %.1fms", q[:50], latency_ms)

    return results
