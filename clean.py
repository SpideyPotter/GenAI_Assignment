import json
import re
from pathlib import Path
from collections import Counter

# ── Config ────────────────────────────────────────────────
INPUT_PATH  = "tnau/cleaned_documents.jsonl"
OUTPUT_PATH = "tnau/processed_documents.jsonl"
IMAGES_DIR  = Path("tnau/images")

# Extensions to keep
KEEP_EXTENSIONS = {".html", ".htm", ""}

# UI chrome images to discard
UI_BLOCKLIST = {
    "icon.png", "icon.jpg", "icon1.png", "icon2.png", "icon3.png",
    "agriculture_banner.gif", "horti_index_banner.gif",
    "new.gif", "arrowlink.png", "index_01.gif", "index_54.gif",
    "bullet-square.jpg", "link_bullet_red.png", "square-icon.png",
    "org-bullet.png", "bullet.png", "bullet-green-icon.png",
    "bullet_round.jpg", "spacer.gif", "arrow.png", "wee_icon.png",
    "bullet_leaf.jpg", "index_31.gif", "index_33.gif", "index_35.gif",
    "index_39.gif", "index_41.gif", "index_43.gif", "index_54.gif",
    "cp_index.jpg",  # site header image, not content
}

# Crop names for metadata tagging
CROP_NAMES = [
    "rice", "paddy", "maize", "sorghum", "ragi", "cumbu", "varagu",
    "panivaragu", "samai", "tenai", "kudiraivali", "blackgram",
    "greengram", "cowpea", "bengalgram", "redgram", "horsegram",
    "soybean", "groundnut", "gingelly", "sunflower", "castor",
    "niger", "safflower", "cotton", "jute", "sugarcane", "sugarbeet",
    "wheat", "fingermillet", "banana", "mango", "tomato", "onion",
    "brinjal", "chilli", "turmeric", "ginger", "coconut", "tapioca",
]

# Category detection from URL + title + text
CATEGORY_MAP = {
    "crop_production"    : ["cropproduction", "crop_production", "varieties",
                            "millets", "pulses", "oilseeds", "cereals",
                            "forage", "fibrecrop", "sugarcrop"],
    "crop_protection"    : ["crop_prot", "pest", "disease", "nematode", "ipm",
                            "insect", "biological", "pesticide", "quarantine"],
    "nutrient_management": ["nutrientmgt", "nutrient", "fertilizer", "fertigation"],
    "irrigation"         : ["irrigationmgt", "irrigation"],
    "weed_management"    : ["weedmgt", "weed"],
    "tillage"            : ["tillage"],
    "harvesting"         : ["harvest"],
    "cost_economics"     : ["costofcultivation", "cost"],
    "horticulture"       : ["horticulture", "horti"],
    "organic_farming"    : ["organic"],
    "seed"               : ["seed"],
    "animal_husbandry"   : ["animal", "livestock", "poultry", "cattle", "goat"],
    "fisheries"          : ["fish", "fishery", "prawn", "marine"],
    "forestry"           : ["forestry", "agro_forest", "silviculture"],
    "post_harvest"       : ["postharvest", "post_harvest", "pht", "processing",
                            "storage", "grading", "packaging", "value addition"],
    "schemes"            : ["schemes", "subsidy", "banking", "insurance"],
    "export_import"      : ["export", "import"],
    "agro_meteorology"   : ["agrometeor", "weather", "climate", "rainfall"],
    "sericulture"        : ["seri", "silkworm", "mulberry"],
    "environment"        : ["environment", "pollution", "disaster"],
    "agri_engineering"   : ["engineering", "machinery", "equipment", "farm machine",
                            "bio-energy", "bioenergy", "conservation"],
    "agri_marketing"     : ["marketing", "market", "commodity", "agmarknet",
                            "price", "msp", "minimum support"],
    "plant_nutrition"    : ["plant nutrition", "nutrient deficiency", "micronutrient",
                            "plant growth regulator", "pgr"],
    "biotechnology"      : ["biotechnology", "biotech", "tissue culture", "gmo",
                            "genetic"],
    "crop_improvement"   : ["crop improvement", "variety release", "breeding",
                            "hybrid", "germplasm"],
}

# ── Helpers ───────────────────────────────────────────────

def get_url_extension(url: str) -> str:
    path = url.split("?")[0].split("#")[0]  # strip query/fragment
    suffix = Path(path.split("/")[-1]).suffix.lower()
    return suffix

def extract_and_clean_images(text: str, existing_imgs: list) -> tuple[list, str]:
    """
    Extract image filenames from markdown in text,
    merge with existing metadata images,
    filter UI chrome,
    return (clean_image_list, text_without_image_markdown)
    """
    # Extract from markdown links in text
    found_in_text = re.findall(r'!\[.*?\]\((.*?)\)', text)

    # Combine with metadata images
    all_refs = list(existing_imgs) + found_in_text

    # Deduplicate, get just filename, filter blocklist
    seen = set()
    clean_images = []
    for ref in all_refs:
        name = Path(ref).name
        if name in seen:
            continue
        seen.add(name)
        if name in UI_BLOCKLIST:
            continue
        if not name:
            continue
        # Only keep if file actually exists on disk
        if (IMAGES_DIR / name).exists():
            clean_images.append(name)

    # Strip image markdown from text
    clean_text = re.sub(r'!\[.*?\]\(.*?\)', '', text)
    clean_text = re.sub(r'Related Images for RAG:\s*', '', clean_text)
    clean_text = re.sub(r'\n{3,}', '\n\n', clean_text)
    clean_text = re.sub(r'[ \t]{2,}', ' ', clean_text)
    clean_text = clean_text.strip()

    return clean_images, clean_text

def get_word_count(text: str) -> int:
    return len(text.split())

def get_quality(word_count: int) -> str:
    if word_count > 200:
        return "rich"
    elif word_count > 50:
        return "medium"
    return "nav_only"

def get_category(url: str, title: str, text: str = "") -> str:
    # Combine URL + title + first 500 chars of text for signal
    combined = (url + " " + title + " " + text[:500]).lower()
    for category, keywords in CATEGORY_MAP.items():
        if any(kw in combined for kw in keywords):
            return category
    return "general"

def get_crops(text: str, title: str) -> list:
    combined = (text + " " + title).lower()
    return [crop for crop in CROP_NAMES if crop in combined]

# ── Main pipeline ─────────────────────────────────────────

kept    = 0
dropped = 0
drop_reasons = Counter()

out_file = open(OUTPUT_PATH, "w")

with open(INPUT_PATH) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        record = json.loads(line)
        url    = record.get("url", "")
        ext    = get_url_extension(url)

        # ── Filter: drop non-HTML records ──
        if ext not in KEEP_EXTENSIONS:
            dropped += 1
            drop_reasons[ext or "no_ext"] += 1
            continue

        # ── Extract + clean images ──
        raw_text       = record.get("text", "")
        existing_imgs  = record.get("metadata", {}).get("images", [])
        clean_images, clean_text = extract_and_clean_images(raw_text, existing_imgs)

        # ── Word count + quality ──
        wc      = get_word_count(clean_text)
        quality = get_quality(wc)

        # ── Category + crops ──
        title    = record.get("title", "")
        category = get_category(url, title, clean_text)
        crops    = get_crops(clean_text, title)

        # ── Build output record ──
        out_record = {
            "url"       : url,
            "title"     : title,
            "text"      : clean_text,
            "source"    : record.get("source", "tnau"),
            "language"  : record.get("language", "en"),
            "timestamp" : record.get("timestamp", ""),
            "metadata"  : {
                "category"    : category,
                "crops"       : crops,
                "quality"     : quality,
                "word_count"  : wc,
                "image_files" : clean_images,
                "page_type"   : "index" if "index" in url.lower() else "content",
            }
        }

        out_file.write(json.dumps(out_record, ensure_ascii=False) + "\n")
        kept += 1

out_file.close()

# ── Summary ───────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"INPUT RECORDS  : {kept + dropped}")
print(f"KEPT           : {kept}")
print(f"DROPPED        : {dropped}")
print(f"\nDrop reasons:")
for reason, count in drop_reasons.most_common():
    print(f"  {count:5d}  .{reason}")

# Quality distribution of kept records
out_records = [json.loads(l) for l in open(OUTPUT_PATH)]
quality_dist = Counter(r["metadata"]["quality"] for r in out_records)
print(f"\nQuality distribution of kept records:")
for q, count in quality_dist.most_common():
    print(f"  {q:12s}: {count} ({count/kept*100:.1f}%)")

# Category distribution
cat_dist = Counter(r["metadata"]["category"] for r in out_records)
print(f"\nCategory distribution:")
for cat, count in cat_dist.most_common():
    print(f"  {cat:25s}: {count}")

print(f"\nOutput written to: {OUTPUT_PATH}")
print(f"{'='*50}")