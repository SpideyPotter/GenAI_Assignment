import json
import torch
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────
IMAGES_DIR   = Path("tnau/images")
INPUT_LIST   = "tnau/images_to_caption.txt"
OUTPUT_PATH  = "tnau/image_metadata.jsonl"
BATCH_SIZE   = 16      # safe for 24GB VRAM with BLIP-2
SKIP_EXTS    = {".htm", ".html", ".20virdie", ".pdf"}

# ── Load model ────────────────────────────────────────────
print("Loading BLIP-2 model...")
processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
model     = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b",
    torch_dtype=torch.float16,
    device_map="cuda"
)
model.eval()
print("Model loaded.\n")

# ── Load image list ───────────────────────────────────────
to_caption = [l.strip() for l in open(INPUT_LIST) if l.strip()]

# ── Skip already captioned (resume support) ───────────────
already_done = set()
out_path = Path(OUTPUT_PATH)
if out_path.exists():
    with open(out_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                already_done.add(rec["filename"])
    print(f"Resuming — {len(already_done)} already captioned, skipping.")

to_process = [
    name for name in to_caption
    if name not in already_done
]
print(f"Images to process : {len(to_process)}")
print(f"Batch size        : {BATCH_SIZE}\n")

# ── Helpers ───────────────────────────────────────────────

def load_image(name: str):
    """Load image, return PIL Image or None on failure."""
    ext = Path(name).suffix.lower()
    if ext in SKIP_EXTS:
        return None
    path = IMAGES_DIR / name
    if not path.exists():
        return None
    try:
        img = Image.open(path).convert("RGB")
        # Skip tiny images — likely icons/spacers
        if img.width < 50 or img.height < 50:
            return None
        return img
    except (UnidentifiedImageError, Exception):
        return None

def caption_batch(names: list, images: list) -> list[dict]:
    """Run BLIP-2 on a batch, return list of result dicts."""
    inputs = processor(
        images=images,
        return_tensors="pt",
        padding=True
    ).to("cuda", torch.float16)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=60,
            num_beams=4,
        )

    captions = processor.batch_decode(output_ids, skip_special_tokens=True)

    results = []
    for name, caption in zip(names, captions):
        results.append({
            "filename" : name,
            "caption"  : caption.strip(),
            "path"     : str(IMAGES_DIR / name),
        })
    return results

# ── Main loop ─────────────────────────────────────────────

skipped  = 0
captioned = 0

with open(OUTPUT_PATH, "a") as out_f:
    batch_names  = []
    batch_images = []

    for name in tqdm(to_process, desc="Captioning"):
        img = load_image(name)

        if img is None:
            # Write a skip record so we don't retry it on resume
            out_f.write(json.dumps({
                "filename" : name,
                "caption"  : "",
                "path"     : str(IMAGES_DIR / name),
                "skipped"  : True
            }, ensure_ascii=False) + "\n")
            skipped += 1
            continue

        batch_names.append(name)
        batch_images.append(img)

        if len(batch_images) == BATCH_SIZE:
            results = caption_batch(batch_names, batch_images)
            for r in results:
                out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
            captioned    += len(results)
            batch_names   = []
            batch_images  = []

    # Flush remaining partial batch
    if batch_images:
        results = caption_batch(batch_names, batch_images)
        for r in results:
            out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
        captioned += len(results)

print(f"\n{'='*50}")
print(f"Captioned : {captioned}")
print(f"Skipped   : {skipped}")
print(f"Output    : {OUTPUT_PATH}")
print(f"{'='*50}")
