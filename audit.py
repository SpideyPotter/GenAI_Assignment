import json
from pathlib import Path
from collections import Counter

JSONL_PATH = "tnau/cleaned_documents.jsonl"
IMAGES_DIR = Path("tnau/images")  # adjust to your actual folder name

# Load all records
records = []
with open(JSONL_PATH) as f:
    for line in f:
        records.append(json.loads(line.strip()))

print(f"\n{'='*50}")
print(f"TOTAL RECORDS: {len(records)}")
print(f"{'='*50}")

# --- Text quality ---
word_counts = []
for r in records:
    text = r.get("text", "")
    # exclude image markdown lines from word count
    lines = [l for l in text.splitlines() if not l.strip().startswith("![")]
    words = len(" ".join(lines).split())
    word_counts.append(words)

quality_dist = Counter(
    "rich"     if w > 200 else
    "medium"   if w > 50  else
    "nav_only"
    for w in word_counts
)
print(f"\nTEXT QUALITY DISTRIBUTION:")
for k, v in quality_dist.most_common():
    print(f"  {k:12s}: {v} pages ({v/len(records)*100:.1f}%)")

print(f"\nWord count stats:")
print(f"  Max : {max(word_counts)}")
print(f"  Min : {min(word_counts)}")
print(f"  Avg : {sum(word_counts)//len(word_counts)}")

# --- Image audit ---
all_image_refs = []
for r in records:
    imgs = r.get("metadata", {}).get("images", [])
    all_image_refs.extend(imgs)

print(f"\nIMAGE REFERENCES IN JSONL:")
print(f"  Total refs (with duplicates) : {len(all_image_refs)}")
print(f"  Unique filenames             : {len(set(Path(i).name for i in all_image_refs))}")

# Top 20 most repeated image filenames (these are likely UI chrome)
name_counts = Counter(Path(i).name for i in all_image_refs)
print(f"\nTop 20 most repeated image filenames:")
for name, count in name_counts.most_common(20):
    print(f"  {count:5d}x  {name}")

# --- Cross-reference with local disk ---
local_images = set(f.name for f in IMAGES_DIR.iterdir() if f.is_file())
referenced_names = set(Path(i).name for i in all_image_refs)

in_both    = referenced_names & local_images
in_jsonl_only  = referenced_names - local_images
in_disk_only   = local_images - referenced_names

print(f"\nIMAGE CROSS-REFERENCE (JSONL vs Disk):")
print(f"  Referenced in JSONL + exist on disk : {len(in_both)}")
print(f"  Referenced in JSONL but missing on disk : {len(in_jsonl_only)}")
print(f"  On disk but never referenced in JSONL   : {len(in_disk_only)}")

# --- Category distribution from URLs ---
url_keywords = {
    "crop_production"    : ["cropproduction", "crop_production", "varieties", "millets", "pulses", "oilseeds", "cereals"],
    "crop_protection"    : ["crop_prot", "pest", "disease", "nematode", "ipm"],
    "nutrient_management": ["nutrientmgt", "nutrient", "fertilizer"],
    "irrigation"         : ["irrigationmgt", "irrigation"],
    "weed_management"    : ["weedmgt", "weed"],
    "tillage"            : ["tillage"],
    "harvesting"         : ["harvest"],
    "cost_economics"     : ["costofcultivation", "cost"],
    "horticulture"       : ["horticulture"],
    "organic"            : ["organic"],
    "seed"               : ["seed"],
    "export_import"      : ["export", "import"],
    "schemes"            : ["schemes", "subsidy"],
}

cat_counts = Counter()
for r in records:
    url = r.get("url", "").lower()
    matched = False
    for cat, keywords in url_keywords.items():
        if any(kw in url for kw in keywords):
            cat_counts[cat] += 1
            matched = True
            break
    if not matched:
        cat_counts["general"] += 1

print(f"\nCATEGORY DISTRIBUTION (from URLs):")
for cat, count in cat_counts.most_common():
    print(f"  {cat:25s}: {count}")

print(f"\n{'='*50}")
print("Audit complete.")