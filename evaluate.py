#!/usr/bin/env python3
"""
evaluate.py — Comprehensive evaluation for Assignment 1 & 2.

Runs two evaluations and prints a single results table:

  [A2] Base vs Fine-tuned model
       Loads the base LLaMA-3.1-8B and the QLoRA fine-tuned AgriBot on the
       held-out val set and computes BLEU-1, BLEU-4, ROUGE-1, ROUGE-L.

  [A1] RAG configuration comparison
       Runs the same questions through three configurations:
         Config A — no RAG (base model, no context)
         Config B — RAG + base model
         Config C — RAG + fine-tuned AgriBot  (production system)
       Computes ROUGE-L for each vs the ground-truth answers in val.jsonl.

Requirements:
    pip install rouge-score nltk

Run:
    python3 evaluate.py                  # all evals, first 50 val examples
    python3 evaluate.py --n 20           # faster, 20 examples
    python3 evaluate.py --skip-base      # skip base model (saves VRAM)
    python3 evaluate.py --a1-only        # only RAG config comparison
    python3 evaluate.py --a2-only        # only base vs fine-tuned
    python3 evaluate.py --device cpu     # run on CPU (slow)
"""

import os
import re
import json
import time
import argparse
import logging
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("evaluate")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

VAL_PATH        = Path("final_dataset/val.jsonl")
CHROMA_PATH     = os.getenv("CHROMA_PATH",    "chromadb")
COLLECTION_NAME = os.getenv("COLLECTION_NAME","tnau_agri")
EMBED_MODEL     = os.getenv("EMBED_MODEL",    "BAAI/bge-large-en-v1.5")
EMBED_DEVICE    = os.getenv("EMBED_DEVICE",   "cuda")
BASE_MODEL      = os.getenv("BASE_MODEL",     "meta-llama/Meta-Llama-3.1-8B-Instruct")
ADAPTER_PATH    = os.getenv("ADAPTER_PATH",   "agribot_llama3/final")
MAX_NEW_TOKENS  = 256
TEMPERATURE     = 0.1
N_CHUNKS        = 3

# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_rouge(predictions: list[str], references: list[str]) -> dict:
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1 = r2 = rl = 0.0
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        r1 += scores["rouge1"].fmeasure
        r2 += scores["rouge2"].fmeasure
        rl += scores["rougeL"].fmeasure
    n = max(len(predictions), 1)
    return {"ROUGE-1": round(r1/n, 4), "ROUGE-2": round(r2/n, 4), "ROUGE-L": round(rl/n, 4)}


def compute_bleu(predictions: list[str], references: list[str]) -> dict:
    import nltk
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)

    smooth = SmoothingFunction().method1
    b1 = b4 = 0.0
    for pred, ref in zip(predictions, references):
        pred_tok = pred.lower().split()
        ref_tok  = [ref.lower().split()]
        b1 += sentence_bleu(ref_tok, pred_tok, weights=(1,0,0,0), smoothing_function=smooth)
        b4 += sentence_bleu(ref_tok, pred_tok, weights=(.25,.25,.25,.25), smoothing_function=smooth)
    n = max(len(predictions), 1)
    return {"BLEU-1": round(b1/n, 4), "BLEU-4": round(b4/n, 4)}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_path: str, adapter_path: Optional[str],
               load_in_4bit: bool, device: str):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    log.info("Loading tokenizer: %s", model_path)
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    log.info("Loading model (4bit=%s): %s", load_in_4bit, model_path)
    bnb = None
    if load_in_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.bfloat16 if not load_in_4bit else None,
        trust_remote_code=True,
    )
    if adapter_path and Path(adapter_path).exists():
        log.info("Applying QLoRA adapters: %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return tok, model


def generate(tok, model, prompt: str) -> str:
    import torch
    inputs = tok(prompt, return_tensors="pt", truncation=True,
                 max_length=3072).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=max(TEMPERATURE, 1e-4),
            do_sample=TEMPERATURE > 0.01,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
    new_ids = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_ids, skip_special_tokens=True).strip()


def build_prompt_no_rag(tok, instruction: str) -> str:
    messages = [
        {"role": "system",  "content":
         "You are an expert agricultural assistant. Answer the question concisely."},
        {"role": "user",    "content": instruction},
    ]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return (f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                f"You are an expert agricultural assistant.<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n{instruction}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n")


SYSTEM_PROMPT = (
    "You are AgriBot, an expert agricultural assistant trained on TNAU "
    "recommendations. Answer using ONLY the provided context. "
    "Be concise and specific."
)

def build_prompt_rag(tok, instruction: str, context: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {instruction}"},
    ]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return (f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                f"{SYSTEM_PROMPT}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n"
                f"Context:\n{context}\n\nQuestion: {instruction}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n")


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def load_retriever():
    from sentence_transformers import SentenceTransformer
    import chromadb
    embedder   = SentenceTransformer(EMBED_MODEL, device=EMBED_DEVICE)
    client     = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(COLLECTION_NAME)
    log.info("ChromaDB collection: %d chunks", collection.count())
    return embedder, collection


def retrieve_context(embedder, collection, query: str, n: int = N_CHUNKS) -> str:
    vec = embedder.encode(query, normalize_embeddings=True,
                          show_progress_bar=False).tolist()
    raw = collection.query(
        query_embeddings=[vec], n_results=n * 2,
        include=["documents", "metadatas", "distances"],
    )
    parts, seen = [], set()
    for text, meta, dist in zip(raw["documents"][0], raw["metadatas"][0], raw["distances"][0]):
        url = meta.get("url", "")
        if url in seen: continue
        seen.add(url)
        parts.append(f"[{meta.get('title','')}]\n{text[:600]}")
        if len(parts) >= n: break
    return "\n\n---\n\n".join(parts)


# ---------------------------------------------------------------------------
# Evaluation runners
# ---------------------------------------------------------------------------

def eval_a2(val_examples: list[dict], tok_base, model_base,
            tok_ft, model_ft, args) -> dict:
    """Assignment 2: base model vs fine-tuned model."""
    log.info("A2: Generating answers with base model ...")
    preds_base, preds_ft, refs = [], [], []

    for ex in val_examples:
        instruction = ex.get("instruction", "")
        reference   = ex.get("output", "")
        refs.append(reference)

        prompt_base = build_prompt_no_rag(tok_base, instruction)
        prompt_ft   = build_prompt_rag(tok_ft, instruction, ex.get("input","")) \
                      if ex.get("input") else build_prompt_no_rag(tok_ft, instruction)

        preds_base.append(generate(tok_base, model_base, prompt_base))
        preds_ft.append(generate(tok_ft,   model_ft,   prompt_ft))

    metrics_base = {**compute_bleu(preds_base, refs), **compute_rouge(preds_base, refs)}
    metrics_ft   = {**compute_bleu(preds_ft,   refs), **compute_rouge(preds_ft,   refs)}
    return {"base": metrics_base, "finetuned": metrics_ft,
            "preds_base": preds_base, "preds_ft": preds_ft, "refs": refs}


def eval_a1_configs(val_examples: list[dict], embedder, collection,
                    tok_base, model_base, tok_ft, model_ft) -> dict:
    """Assignment 1: no-RAG vs RAG-base vs RAG-finetuned."""
    log.info("A1: Evaluating three RAG configurations ...")
    preds_a, preds_b, preds_c, refs = [], [], [], []

    for ex in val_examples:
        instruction = ex.get("instruction", "")
        reference   = ex.get("output", "")
        refs.append(reference)

        context = retrieve_context(embedder, collection, instruction)

        # Config A: no RAG, base model
        pa = build_prompt_no_rag(tok_base, instruction)
        preds_a.append(generate(tok_base, model_base, pa))

        # Config B: RAG + base model
        pb = build_prompt_rag(tok_base, instruction, context)
        preds_b.append(generate(tok_base, model_base, pb))

        # Config C: RAG + fine-tuned AgriBot
        pc = build_prompt_rag(tok_ft, instruction, context)
        preds_c.append(generate(tok_ft, model_ft, pc))

    return {
        "no_rag_base":  compute_rouge(preds_a, refs),
        "rag_base":     compute_rouge(preds_b, refs),
        "rag_finetuned":compute_rouge(preds_c, refs),
    }


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def print_a2(results: dict, examples: list[dict]):
    print("\n" + "="*70)
    print("  ASSIGNMENT 2 — Base Model vs Fine-tuned AgriBot")
    print("="*70)
    cols = ["BLEU-1", "BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L"]
    print(f"  {'Model':<30} " + " ".join(f"{c:>10}" for c in cols))
    print("  " + "-"*66)
    for label, key in [("LLaMA-3.1-8B (base)", "base"),
                        ("AgriBot (fine-tuned)", "finetuned")]:
        m = results[key]
        print(f"  {label:<30} " + " ".join(f"{m.get(c,0):>10.4f}" for c in cols))
    print("="*70)

    # Sample outputs
    print("\n  Sample predictions (first 3 examples):")
    for i in range(min(3, len(examples))):
        q   = examples[i].get("instruction","")[:80]
        ref = results["refs"][i][:120]
        pb  = results["preds_base"][i][:120]
        pf  = results["preds_ft"][i][:120]
        print(f"\n  Q: {q}")
        print(f"  Reference    : {ref}...")
        print(f"  Base model   : {pb}...")
        print(f"  Fine-tuned   : {pf}...")
    print("="*70)


def print_a1(results: dict):
    print("\n" + "="*70)
    print("  ASSIGNMENT 1 — RAG Configuration Comparison (ROUGE-L metric)")
    print("="*70)
    configs = [
        ("Config A: No RAG, base model",         "no_rag_base"),
        ("Config B: RAG + base model",           "rag_base"),
        ("Config C: RAG + fine-tuned AgriBot",   "rag_finetuned"),
    ]
    cols = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    print(f"  {'Configuration':<40} " + " ".join(f"{c:>10}" for c in cols))
    print("  " + "-"*66)
    for label, key in configs:
        m = results[key]
        print(f"  {label:<40} " + " ".join(f"{m.get(c,0):>10.4f}" for c in cols))
    print("="*70)
    print("  Improvement of Config C over Config A:")
    r_a = results["no_rag_base"]
    r_c = results["rag_finetuned"]
    for c in cols:
        delta = r_c.get(c,0) - r_a.get(c,0)
        print(f"    {c}: {'+' if delta>=0 else ''}{delta:.4f}")
    print("="*70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",          type=int, default=50,
                        help="Number of val examples to evaluate")
    parser.add_argument("--skip-base",  action="store_true",
                        help="Skip base model evaluation (saves VRAM/time)")
    parser.add_argument("--a1-only",    action="store_true")
    parser.add_argument("--a2-only",    action="store_true")
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--no-4bit",    action="store_true")
    args = parser.parse_args()

    if not VAL_PATH.exists():
        log.error("Val set not found: %s", VAL_PATH)
        raise SystemExit(1)

    # -- Load val examples --
    val_all = []
    with open(VAL_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                val_all.append(json.loads(line))
    val_examples = val_all[:args.n]
    log.info("Loaded %d val examples (total=%d)", len(val_examples), len(val_all))

    load_in_4bit = not args.no_4bit

    # -- Always load fine-tuned model --
    log.info("Loading fine-tuned AgriBot ...")
    tok_ft, model_ft = load_model(BASE_MODEL, ADAPTER_PATH, load_in_4bit, args.device)

    # -- Optionally load base model --
    tok_base = model_base = None
    if not args.skip_base:
        log.info("Loading base model (no adapters) ...")
        tok_base, model_base = load_model(BASE_MODEL, None, load_in_4bit, args.device)
    else:
        log.info("Skipping base model (--skip-base set) — A2 comparison will be skipped")

    # -- Load retriever for A1 --
    embedder = collection = None
    if not args.a2_only:
        log.info("Loading ChromaDB retriever ...")
        embedder, collection = load_retriever()

    # -- Run evaluations --
    a2_results = a1_results = None

    if not args.a1_only and tok_base is not None:
        a2_results = eval_a2(val_examples, tok_base, model_base, tok_ft, model_ft, args)
        print_a2(a2_results, val_examples)

    if not args.a2_only and embedder is not None:
        if tok_base is None:
            log.warning("Base model not loaded — Config A and B will use fine-tuned model")
            tok_base, model_base = tok_ft, model_ft
        a1_results = eval_a1_configs(
            val_examples, embedder, collection, tok_base, model_base, tok_ft, model_ft
        )
        print_a1(a1_results)

    # -- Save results JSON --
    out = {}
    if a2_results:
        out["assignment2"] = {
            "base_model":     a2_results["base"],
            "finetuned_model":a2_results["finetuned"],
            "n_examples":     len(val_examples),
        }
    if a1_results:
        out["assignment1"] = {**a1_results, "n_examples": len(val_examples)}

    if out:
        out_path = Path("evaluation_results.json")
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        log.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
