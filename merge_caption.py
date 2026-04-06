import json
from pathlib import Path
from tqdm import tqdm

CHUNKS_PATH   = "tnau/chunked_documents.jsonl"
CAPTIONS_PATH = "tnau/image_metadata.jsonl"
OUTPUT_PATH   = "tnau/final_documents.jsonl"

# ── Load caption lookup ───────────────────────────────────
# keyed by filename → caption string
print("Loading captions...")
captions = {}
with open(CAPTIONS_PATH) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("skipped") or not rec.get("caption"):
            continue
        captions[rec["filename"]] = rec["caption"]

print(f"Loaded {len(captions)} captions.")

# ── Merge into chunks ─────────────────────────────────────
merged   = 0
no_image = 0
total    = 0

with open(CHUNKS_PATH) as in_f, open(OUTPUT_PATH, "w") as out_f:
    for line in tqdm(in_f, desc="Merging"):
        line = line.strip()
        if not line:
            continue

        chunk = json.loads(line)
        total += 1

        image_files = chunk["metadata"].get("image_files", [])

        # Collect captions for all images this chunk references
        chunk_captions = []
        for fname in image_files:
            cap = captions.get(fname)
            if cap:
                chunk_captions.append(cap)

        if chunk_captions:
            # Prepend captions to text so they are embedded together
            caption_block = "Images: " + " | ".join(chunk_captions)
            chunk["text"] = caption_block + "\n\n" + chunk["text"]
            chunk["metadata"]["has_images"] = True
            merged += 1
        else:
            chunk["metadata"]["has_images"] = False
            no_image += 1

        out_f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print(f"\n{'='*50}")
print(f"Total chunks     : {total}")
print(f"With captions    : {merged}")
print(f"Without captions : {no_image}")
print(f"Output           : {OUTPUT_PATH}")
print(f"{'='*50}")
