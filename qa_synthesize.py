import json
import time
import random
import requests
import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────
CHROMA_DIR      = "chromadb"
OUTPUT_PATH     = "tnau/synthesized_qa.jsonl"
IMAGES_DIR      = Path("tnau/images")

OLLAMA_URL      = "http://localhost:11434/api/generate"

# Model routing — best model per task type
MODEL_ROUTING = {
    "qa"          : "mistral:7b-instruct",
    "seed_advice" : "mistral:7b-instruct",
    "stepwise"    : "deepseek-r1:32b",
    "pest_disease": "deepseek-r1:32b",
}

# How many QA pairs to generate per seed query
RESULTS_PER_QUERY = 10

# Minimum chunk word count to be worth synthesizing
MIN_WORDS = 40

# ── Seed queries (from your friend's script) ──────────────
SEED_QUERIES = [
    "rice cultivation practices seed rate spacing",
    "paddy transplanting method nursery preparation",
    "wheat sowing time variety selection",
    "maize hybrid seed cultivation method",
    "cotton sowing method plant population",
    "sugarcane planting ratoon management",
    "groundnut variety selection pod yield",
    "soybean seed treatment inoculation",
    "sunflower spacing fertilizer schedule",
    "blackgram greengram pulse cultivation",
    "chickpea redgram legume production",
    "sorghum bajra millet cultivation",
    "ragi finger millet agronomic practices",
    "rice blast brown planthopper pest control",
    "cotton bollworm whitefly pesticide spray",
    "tomato leaf curl virus disease management",
    "chilli thrips mite infestation control",
    "groundnut tikka disease fungicide",
    "sugarcane early shoot borer management",
    "maize fall armyworm integrated pest management",
    "blackgram yellow mosaic virus control",
    "brinjal shoot fruit borer management",
    "mango hopper anthracnose disease spray",
    "rice nitrogen phosphorus potassium fertilizer dose",
    "cotton npk micronutrient fertilizer schedule",
    "sugarcane fertilizer split application",
    "maize zinc deficiency foliar spray",
    "soil test based fertilizer recommendation",
    "organic manure compost FYM application rate",
    "biofertilizer azospirillum phosphobacteria",
    "groundnut gypsum calcium sulphur application",
    "rice water management flood irrigation",
    "drip irrigation sugarcane water saving",
    "sprinkler irrigation groundnut schedule",
    "critical irrigation stages wheat cotton",
    "soil moisture deficit irrigation scheduling",
    "micro irrigation subsidy drip sprinkler",
    "rice paddy harvesting moisture threshing",
    "wheat harvesting combine machinery",
    "cotton picking stages fiber quality",
    "groundnut pod maturity harvesting",
    "sugarcane maturity test harvesting",
    "maize cob harvest drying storage",
    "tomato hybrid variety high yield cultivation",
    "onion transplanting spacing irrigation",
    "banana tissue culture planting spacing",
    "mango grafting pruning orchard management",
    "coconut planting spacing manure",
    "turmeric ginger rhizome planting",
    "chilli capsicum nursery transplanting",
    "organic rice cultivation green manure",
    "vermicompost preparation application rate",
    "neem panchagavya biopesticide preparation",
    "organic certification standards practices",
    "natural farming jeevamrutham preparation",
    "certified seed production quality standards",
    "seed treatment fungicide insecticide",
    "seed rate germination test variety",
    "hybrid seed production isolation distance",
    "rice weed control herbicide pre emergence",
    "cotton weed management critical period",
    "sugarcane interculture weed control",
    "direct seeded rice weed management",
    "paddy milling processing storage",
    "groundnut storage aflatoxin prevention",
    "onion storage curing post harvest loss",
    "tomato grading packaging cold storage",
    "PM KISAN farmer subsidy scheme",
    "crop insurance PMFBY scheme",
    "soil health card scheme",
    "drip irrigation subsidy TNAU scheme",
    "agricultural mechanization subsidy tractor",
    "dairy cattle feed management milk yield",
    "poultry layer broiler management",
    "goat sheep rearing fodder management",
    "weather based crop advisory rainfall",
    "drought stress management crop",
    "flood management waterlogged crop",
    "deficiency symptoms nitrogen phosphorus crop",
    "micronutrient boron zinc iron deficiency",
    "foliar spray nutrient management",
    "bt cotton transgenic variety management",
    "tissue culture banana sugarcane production",
    "cost of cultivation rice cotton economics",
    "farm income profitability crop enterprise",
]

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

# Category → task type routing
CATEGORY_TASK_MAP = {
    "crop_production"    : "qa",
    "crop_protection"    : "pest_disease",
    "nutrient_management": "qa",
    "irrigation"         : "stepwise",
    "weed_management"    : "pest_disease",
    "harvesting"         : "stepwise",
    "horticulture"       : "qa",
    "organic_farming"    : "stepwise",
    "seed"               : "seed_advice",
    "animal_husbandry"   : "qa",
    "fisheries"          : "qa",
    "forestry"           : "qa",
    "post_harvest"       : "stepwise",
    "schemes"            : "qa",
    "agri_marketing"     : "qa",
    "environment"        : "qa",
    "agro_meteorology"   : "qa",
    "cost_economics"     : "qa",
    "general"            : "qa",
}

# ── Load ChromaDB + embedder ──────────────────────────────
print("Loading ChromaDB and embedding model...")
client     = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_collection("tnau_agri")
embedder   = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cuda")
print(f"Index loaded — {collection.count()} chunks available.\n")

# ── Load already done chunk_ids (resume support) ──────────
done_chunks = set()
out_path    = Path(OUTPUT_PATH)
if out_path.exists():
    with open(out_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            done_chunks.add(rec.get("chunk_id", ""))
    print(f"Resuming — {len(done_chunks)} chunks already processed.\n")

# ── Ollama call ───────────────────────────────────────────
def call_ollama(model: str, prompt: str, retries: int = 3) -> str | None:
    num_predict = 1024 if "deepseek" in model else 512
    for attempt in range(retries):
        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model" : model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,   # low temp — factual extraction
                        "num_predict": num_predict,
                    }
                },
                timeout=120
            )
            if response.status_code == 200:
                return response.json().get("response", "").strip()
        except requests.exceptions.Timeout:
            print(f"  Timeout on attempt {attempt+1}, retrying...")
            time.sleep(5)
        except Exception as e:
            print(f"  Error: {e}, retrying...")
            time.sleep(5)
    return None

# ── Parse JSON from model output ──────────────────────────
def parse_qa_response(raw: str) -> dict | None:
    if not raw:
        return None
    # Strip DeepSeek <think>...</think> tags if present
    if "<think>" in raw:
        raw = raw[raw.rfind("</think>") + len("</think>"):].strip()
    # Find JSON object in response
    start = raw.find("{")
    end   = raw.rfind("}") + 1
    if start == -1 or end == 0:
        return None
    try:
        parsed = json.loads(raw[start:end])
        if "instruction" in parsed and "output" in parsed:
            # Fix: model sometimes returns fields as lists
            if isinstance(parsed["output"], list):
                parsed["output"] = " ".join(str(x) for x in parsed["output"])
            if isinstance(parsed["instruction"], list):
                parsed["instruction"] = " ".join(str(x) for x in parsed["instruction"])
            # Basic quality check
            if len(parsed["instruction"].split()) < 5:
                return None
            if len(parsed["output"].split()) < 10:
                return None
            return parsed
    except json.JSONDecodeError:
        return None
    return None

# ── Main synthesis loop ───────────────────────────────────
total_generated = 0
total_skipped   = 0

out_file = open(OUTPUT_PATH, "a")

for query in tqdm(SEED_QUERIES, desc="Seed queries"):

    # Retrieve top chunks for this query
    embedding = embedder.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=RESULTS_PER_QUERY,
        where={"chunk_type": "content"}  # skip nav chunks
    )

    chunk_ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    for chunk_id, chunk_text, meta in zip(chunk_ids, documents, metadatas):

        # Skip if already processed
        if chunk_id in done_chunks:
            continue

        # Skip if too short
        if len(chunk_text.split()) < MIN_WORDS:
            total_skipped += 1
            done_chunks.add(chunk_id)
            continue

        # Route to task type and model
        category  = meta.get("category", "general")
        task_type = CATEGORY_TASK_MAP.get(category, "qa")
        model     = MODEL_ROUTING[task_type]

        # Build prompt
        prompt = PROMPT_TEMPLATES[task_type].format(chunk=chunk_text)

        # Call model
        raw_response = call_ollama(model, prompt)
        parsed       = parse_qa_response(raw_response)

        if parsed is None:
            total_skipped += 1
            done_chunks.add(chunk_id)
            continue

        # Build output record
        record = {
            "instruction": parsed["instruction"],
            "input"      : "",
            "output"     : parsed["output"],
            "chunk_id"   : chunk_id,
            "task_type"  : task_type,
            "model"      : model,
            "metadata"   : {
                "source_url" : meta.get("url", ""),
                "category"   : category,
                "crops"      : meta.get("crops", ""),
                "has_images" : meta.get("has_images", "False"),
                "quality"    : meta.get("quality", ""),
            }
        }

        out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        out_file.flush()
        done_chunks.add(chunk_id)
        total_generated += 1

out_file.close()

print(f"\n{'='*50}")
print(f"Seed queries processed : {len(SEED_QUERIES)}")
print(f"QA pairs generated     : {total_generated}")
print(f"Chunks skipped         : {total_skipped}")
print(f"Output                 : {OUTPUT_PATH}")
print(f"{'='*50}")
