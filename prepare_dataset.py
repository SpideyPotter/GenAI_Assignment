import json
import random
from pathlib import Path
from datasets import load_dataset, Dataset

# ── Config ────────────────────────────────────────────────
QA_FILES = [
    "tnau/synthesized_qa.jsonl",
    "tnau/synthesized_qa_full.jsonl",
    "tnau/training_data.jsonl",
]
OUTPUT_DIR    = "final_dataset"
TRAIN_SPLIT   = 0.95
RANDOM_SEED   = 42

Path(OUTPUT_DIR).mkdir(exist_ok=True)

# ── Load local QA files ───────────────────────────────────
local_pairs = []
seen_instructions = set()

for path in QA_FILES:
    p = Path(path)
    if not p.exists():
        print(f"Skipping missing file: {path}")
        continue
    count = 0
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue

            instruction = r.get("instruction", "").strip()
            output      = r.get("output", "").strip()

            # Quality filters
            if not instruction or not output:
                continue
            if len(instruction.split()) < 5:
                continue
            if len(output.split()) < 15:
                continue
            # Deduplicate by instruction
            if instruction in seen_instructions:
                continue

            seen_instructions.add(instruction)
            local_pairs.append({
                "instruction": instruction,
                "input"      : r.get("input", ""),
                "output"     : output,
                "source"     : r.get("metadata", {}).get("source", "tnau") \
                               if isinstance(r.get("metadata"), dict) else "tnau"
            })
            count += 1
    print(f"Loaded {count} pairs from {path}")

print(f"\nLocal pairs after dedup + filter: {len(local_pairs)}")

# ── Load KisanVaani dataset ───────────────────────────────
print("\nLoading KisanVaani dataset...")
kv_dataset = load_dataset(
    "KisanVaani/agriculture-qa-english-only",
    split="train"
)
print(f"KisanVaani raw records: {len(kv_dataset)}")

kv_pairs = []
for row in kv_dataset:
    question = str(row.get("question", "")).strip()
    answer   = str(row.get("answers", "")).strip()

    if not question or not answer:
        continue
    if question in seen_instructions:
        continue

    seen_instructions.add(question)
    kv_pairs.append({
        "instruction": question,
        "input"      : "",
        "output"     : answer,
        "source"     : "kisanvaani"
    })
print(f"KisanVaani pairs after filter: {len(kv_pairs)}")

# ── Combine + shuffle ─────────────────────────────────────
all_pairs = local_pairs + kv_pairs
random.seed(RANDOM_SEED)
random.shuffle(all_pairs)

print(f"\nTotal pairs before split : {len(all_pairs)}")

# ── Train / val split ─────────────────────────────────────
split_idx   = int(len(all_pairs) * TRAIN_SPLIT)
train_pairs = all_pairs[:split_idx]
val_pairs   = all_pairs[split_idx:]

print(f"Train : {len(train_pairs)}")
print(f"Val   : {len(val_pairs)}")

# ── Format for LLaMA-3.1-Instruct ────────────────────────
# LLaMA 3 chat template format
def format_llama3(example: dict) -> dict:
    instruction = example["instruction"]
    inp         = example.get("input", "").strip()
    output      = example["output"]

    if inp:
        user_content = f"{instruction}\n\n{inp}"
    else:
        user_content = instruction

    text = (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        "You are AgriBot, an agricultural assistant trained on recommendations "
        "from TNAU (Tamil Nadu Agricultural University), ApniKheti, and KisanVaani. "
        "You provide accurate, practical farming advice to Indian farmers."
        "<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_content}"
        "<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{output}"
        "<|eot_id|>"
    )
    return {"text": text}

# ── Save as HuggingFace datasets ──────────────────────────
train_dataset = Dataset.from_list(train_pairs)
val_dataset   = Dataset.from_list(val_pairs)

train_dataset = train_dataset.map(format_llama3)
val_dataset   = val_dataset.map(format_llama3)

train_dataset.save_to_disk(f"{OUTPUT_DIR}/train")
val_dataset.save_to_disk(f"{OUTPUT_DIR}/val")

# Also save raw JSONL for inspection
with open(f"{OUTPUT_DIR}/train.jsonl", "w") as f:
    for r in train_pairs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

with open(f"{OUTPUT_DIR}/val.jsonl", "w") as f:
    for r in val_pairs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# ── Source distribution ───────────────────────────────────
from collections import Counter
sources = Counter(r["source"] for r in all_pairs)
print(f"\nSource distribution:")
for s, c in sources.most_common():
    print(f"  {s:15s}: {c} ({c/len(all_pairs)*100:.1f}%)")

print(f"\nDataset saved to {OUTPUT_DIR}/")
print("Ready for fine-tuning.")
