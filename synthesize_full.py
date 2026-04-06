import json
import time
import requests
from pathlib import Path
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────
INPUT_PATH  = "tnau/final_documents.jsonl"
OUTPUT_PATH = "tnau/synthesized_qa_full.jsonl"
OLLAMA_URL  = "http://localhost:11434/api/generate"
MIN_WORDS   = 40

# Model routing per task type
MODEL_ROUTING = {
    "qa"          : "mistral:7b-instruct",
    "seed_advice" : "mistral:7b-instruct",
    "stepwise"    : "deepseek-r1:32b",
    "pest_disease": "deepseek-r1:32b",
}

# Category → task type
CATEGORY_TASK_MAP = {
    "crop_production"   : "qa",
    "crop_protection"   : "pest_disease",
    "nutrient_management": "qa",
    "irrigation"        : "stepwise",
    "weed_management"   : "pest_disease",
    "harvesting"        : "stepwise",
    "horticulture"      : "qa",
    "organic_farming"   : "stepwise",
    "seed"              : "seed_advice",
    "animal_husbandry"  : "qa",
    "fisheries"         : "qa",
    "forestry"          : "qa",
    "post_harvest"      : "stepwise",
    "schemes"           : "qa",
    "agri_marketing"    : "qa",
    "environment"       : "qa",
    "agro_meteorology"  : "qa",
    "cost_economics"    : "qa",
    "sericulture"       : "qa",
    "tillage"           : "stepwise",
    "crop_improvement"  : "qa",
    "agri_engineering"  : "stepwise",
    "plant_nutrition"   : "qa",
    "biotechnology"     : "qa",
    "export_import"     : "qa",
    "general"           : "qa",
}

# ── Prompt templates ──────────────────────────────────────
PROMPT_TEMPLATES = {

    "qa": """\
You are an agricultural knowledge assistant trained on TNAU (Tamil Nadu Agricultural University) recommendations.

Using ONLY the information in the context below, generate ONE clear question a farmer might ask and a complete, accurate answer based strictly on the context. Do not add information not present in the context.

Context:
{chunk}

Output a JSON object with exactly these two keys:
{{
  "instruction": "<the farmer's question>",
  "output": "<complete answer based on context>"
}}
Return only the JSON object, no other text.""",

    "stepwise": """\
You are an agricultural extension expert providing step-by-step guidance to farmers based on TNAU recommendations.

Using ONLY the information in the context below, write ONE instruction asking for step-by-step guidance on a farming practice, and provide a numbered step-by-step answer.

Context:
{chunk}

Output a JSON object with exactly these two keys:
{{
  "instruction": "<ask for step-by-step guidance on a specific practice from the context>",
  "output": "<numbered step-by-step answer using only information from the context>"
}}
Return only the JSON object, no other text.""",

    "pest_disease": """\
You are a crop protection specialist providing pest and disease management advice based on TNAU recommendations.

Using ONLY the information in the context below, generate ONE question about identifying or managing a pest, disease, or weed problem, and a detailed answer including symptoms, cause, and management options.

Context:
{chunk}

Output a JSON object with exactly these two keys:
{{
  "instruction": "<question about pest/disease identification or management>",
  "output": "<detailed answer covering symptoms, cause, and management based on the context>"
}}
Return only the JSON object, no other text.""",

    "seed_advice": """\
You are a seed and variety selection expert providing recommendations based on TNAU guidelines.

Using ONLY the information in the context below, generate ONE question about seed selection, variety choice, seed treatment, or seed rate, and provide a specific recommendation.

Context:
{chunk}

Output a JSON object with exactly these two keys:
{{
  "instruction": "<question about seed selection, variety, treatment, or seed rate>",
  "output": "<specific recommendation based on the context>"
}}
Return only the JSON object, no other text.""",
}

# ── Helpers ───────────────────────────────────────────────

def call_ollama(model: str, prompt: str, retries: int = 3) -> str | None:
    num_predict = 1024 if "deepseek" in model else 512
    timeout     = 180  if "deepseek" in model else 120
    for attempt in range(retries):
        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model" : model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "num_predict": num_predict,
                    }
                },
                timeout=timeout
            )
            if response.status_code == 200:
                return response.json().get("response", "").strip()
        except requests.exceptions.Timeout:
            print(f"\n  Timeout attempt {attempt+1}, retrying...")
            time.sleep(5)
        except Exception as e:
            print(f"\n  Error: {e}, retrying...")
            time.sleep(5)
    return None

def parse_qa_response(raw: str) -> dict | None:
    if not raw:
        return None
    if "<think>" in raw:
        raw = raw[raw.rfind("</think>") + len("</think>"):].strip()
    start = raw.find("{")
    end   = raw.rfind("}") + 1
    if start == -1 or end == 0:
        return None
    try:
        parsed = json.loads(raw[start:end])
        if "instruction" in parsed and "output" in parsed:
            if isinstance(parsed["output"], list):
                parsed["output"] = " ".join(str(x) for x in parsed["output"])
            if isinstance(parsed["instruction"], list):
                parsed["instruction"] = " ".join(str(x) for x in parsed["instruction"])
            if len(parsed["instruction"].split()) < 5:
                return None
            if len(parsed["output"].split()) < 10:
                return None
            return parsed
    except json.JSONDecodeError:
        return None
    return None

# ── Load already done chunk_ids ───────────────────────────
done_chunks = set()
out_path    = Path(OUTPUT_PATH)

# Also load previous synthesized_qa.jsonl so we don't redo those chunks
for existing_file in ["tnau/synthesized_qa.jsonl", OUTPUT_PATH]:
    p = Path(existing_file)
    if p.exists():
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    cid = rec.get("chunk_id", "")
                    if cid:
                        done_chunks.add(cid)
                except Exception:
                    continue

print(f"Already processed: {len(done_chunks)} chunks — skipping these.\n")

# ── Main sweep ────────────────────────────────────────────
total_generated = 0
total_skipped   = 0
total_seen      = 0

with open(INPUT_PATH) as in_f, open(OUTPUT_PATH, "a") as out_f:
    for line in tqdm(in_f, desc="Sweeping corpus", total=52248):
        line = line.strip()
        if not line:
            continue

        chunk   = json.loads(line)
        quality = chunk["metadata"].get("quality", "")
        ctype   = chunk.get("chunk_type", "")

        # Only rich and medium content chunks
        if quality not in ("rich", "medium") or ctype != "content":
            continue

        total_seen += 1
        chunk_id    = chunk.get("chunk_id", "")
        chunk_text  = chunk.get("text", "").strip()

        # Skip already done
        if chunk_id in done_chunks:
            continue

        # Skip too short
        if len(chunk_text.split()) < MIN_WORDS:
            total_skipped += 1
            done_chunks.add(chunk_id)
            continue

        # Route to task + model
        category  = chunk["metadata"].get("category", "general")
        task_type = CATEGORY_TASK_MAP.get(category, "qa")
        model     = MODEL_ROUTING[task_type]

        # Generate
        prompt       = PROMPT_TEMPLATES[task_type].format(chunk=chunk_text)
        raw_response = call_ollama(model, prompt)
        parsed       = parse_qa_response(raw_response)

        if parsed is None:
            total_skipped += 1
            done_chunks.add(chunk_id)
            continue

        record = {
            "instruction": parsed["instruction"],
            "input"      : "",
            "output"     : parsed["output"],
            "chunk_id"   : chunk_id,
            "task_type"  : task_type,
            "model"      : model,
            "metadata"   : {
                "source_url": chunk.get("url", ""),
                "category"  : category,
                "crops"     : chunk["metadata"].get("crops", ""),
                "has_images": str(chunk["metadata"].get("has_images", False)),
                "quality"   : quality,
            }
        }

        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
        out_f.flush()
        done_chunks.add(chunk_id)
        total_generated += 1

        # Progress report every 1000 pairs
        if total_generated % 1000 == 0:
            print(f"\n  Generated {total_generated} pairs so far...")

print(f"\n{'='*50}")
print(f"Eligible chunks seen   : {total_seen}")
print(f"QA pairs generated     : {total_generated}")
print(f"Chunks skipped         : {total_skipped}")
print(f"Output                 : {OUTPUT_PATH}")
print(f"{'='*50}")
