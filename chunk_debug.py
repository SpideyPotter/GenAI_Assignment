import json
import hashlib
import sys
import os
import traceback
import resource

INPUT_PATH  = "tnau/processed_documents.jsonl"
OUTPUT_PATH = "tnau/chunked_documents.jsonl"

CHUNK_SIZE    = 400
CHUNK_OVERLAP = 50

# ── Memory helper ──────────────────────────────────────────
def get_mem_mb():
    """RSS memory usage in MB (Linux only)."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:
        return -1

def log(msg):
    mem = get_mem_mb()
    print(f"[MEM={mem:.0f}MB] {msg}", flush=True)

# ── Chunking helpers (unchanged) ───────────────────────────
def make_chunk_id(url: str, index: int) -> str:
    base = hashlib.md5(url.encode()).hexdigest()[:8]
    return f"{base}_c{index}"

def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start  = 0

    while start < len(words):
        end        = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end])

        if end < len(words):
            search_region = " ".join(words[max(end - 50, start):end])
            last_period = max(
                search_region.rfind(". "),
                search_region.rfind(".\n"),
                search_region.rfind("? "),
                search_region.rfind("! "),
            )
            if last_period > 0:
                region_words = search_region[:last_period + 1].split()
                end = max(end - 50, start) + len(region_words)
                chunk_text = " ".join(words[start:end])

        chunks.append(chunk_text.strip())
        start = end - overlap
        if start >= len(words):
            break

    return [c for c in chunks if c.strip()]

def make_chunk_record(chunk_text, index, total, record, chunk_type):
    meta = record["metadata"]
    return {
        "chunk_id"   : make_chunk_id(record["url"], index),
        "text"       : chunk_text,
        "url"        : record["url"],
        "title"      : record.get("title", ""),
        "chunk_index": index,
        "chunk_total": total,
        "chunk_type" : chunk_type,
        "metadata"   : {
            "category"   : meta.get("category", "general"),
            "crops"      : meta.get("crops", []),
            "quality"    : meta.get("quality", ""),
            "image_files": meta.get("image_files", []),
            "page_type"  : meta.get("page_type", "content"),
            "source"     : "tnau",
        }
    }

# ── Pre-flight checks ──────────────────────────────────────
log("=== chunk_debug.py starting ===")
log(f"Python {sys.version}")

input_size_mb = os.path.getsize(INPUT_PATH) / (1024**2)
log(f"Input file: {INPUT_PATH}  ({input_size_mb:.1f} MB)")

# Count lines first (cheap pass to know total)
log("Counting input lines...")
with open(INPUT_PATH) as f:
    total_lines = sum(1 for l in f if l.strip())
log(f"Input lines: {total_lines}")

# ── Main — streaming with per-record error handling ────────
total_chunks     = 0
nav_kept         = 0
content_chunked  = 0
chunk_count_dist = {}
input_count      = 0
error_count      = 0

# Track biggest records seen
max_text_bytes   = 0
max_text_url     = ""
max_line_bytes   = 0

log("Opening files, starting main loop...")

try:
    with open(INPUT_PATH) as in_f, open(OUTPUT_PATH, "w") as out_f:
        for raw_line in in_f:
            line = raw_line.strip()
            if not line:
                continue

            input_count += 1
            line_bytes   = len(raw_line.encode())
            if line_bytes > max_line_bytes:
                max_line_bytes = line_bytes

            # ── Per-record try/except so one bad record doesn't kill run ──
            try:
                record  = json.loads(line)
                quality = record["metadata"]["quality"]
                text    = record.get("text", "").strip()
                url     = record.get("url", "?")

                text_bytes = len(text.encode())
                if text_bytes > max_text_bytes:
                    max_text_bytes = text_bytes
                    max_text_url   = url

                if quality == "nav_only":
                    nav_text = (record.get("title", "") + "\n\n" + text).strip()
                    if not nav_text:
                        continue
                    chunk = make_chunk_record(nav_text, 0, 1, record, "nav")
                    out_f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    nav_kept     += 1
                    total_chunks += 1

                else:
                    if not text:
                        continue
                    chunks = split_into_chunks(text, CHUNK_SIZE, CHUNK_OVERLAP)
                    n = len(chunks)

                    # Warn on suspiciously large records
                    if n > 50:
                        log(f"  ⚠ LARGE RECORD: {n} chunks | {text_bytes/1024:.1f} KB text | {url}")

                    for i, chunk_text in enumerate(chunks):
                        chunk = make_chunk_record(chunk_text, i, n, record, "content")
                        out_f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                        total_chunks += 1

                    content_chunked += 1
                    bucket = (
                        "1 chunk"     if n == 1  else
                        "2-5 chunks"  if n <= 5  else
                        "6-10 chunks" if n <= 10 else
                        "10+ chunks"
                    )
                    chunk_count_dist[bucket] = chunk_count_dist.get(bucket, 0) + 1

            except json.JSONDecodeError as e:
                error_count += 1
                log(f"  ✗ JSON ERROR at record {input_count}: {e}")
                continue
            except KeyError as e:
                error_count += 1
                log(f"  ✗ KEY ERROR at record {input_count} ({record.get('url','?')}): {e}")
                continue
            except Exception as e:
                error_count += 1
                log(f"  ✗ UNEXPECTED ERROR at record {input_count}: {type(e).__name__}: {e}")
                traceback.print_exc()
                continue

            # ── Progress every 100 records ─────────────────────────────
            if input_count % 100 == 0:
                pct = (input_count / total_lines) * 100
                log(f"  [{pct:.1f}%] {input_count}/{total_lines} records | "
                    f"{total_chunks} chunks | errors={error_count} | "
                    f"max_line={max_line_bytes/1024:.1f}KB")
                out_f.flush()   # flush every 100 to confirm writes hit disk

except MemoryError:
    log(f"  ✗✗✗ MEMORY ERROR after {input_count} records!")
    traceback.print_exc()
except OSError as e:
    log(f"  ✗✗✗ OS ERROR (disk full?): {e}")
    traceback.print_exc()
except Exception as e:
    log(f"  ✗✗✗ FATAL ERROR after {input_count} records: {type(e).__name__}: {e}")
    traceback.print_exc()

# ── Summary ────────────────────────────────────────────────
log(f"\n{'='*50}")
log(f"DONE (or crashed — check above)")
log(f"INPUT RECORDS         : {input_count} / {total_lines}")
log(f"Content pages chunked : {content_chunked}")
log(f"Nav pages kept whole  : {nav_kept}")
log(f"TOTAL CHUNKS OUTPUT   : {total_chunks}")
log(f"Parse errors skipped  : {error_count}")
log(f"Largest raw line      : {max_line_bytes/1024:.1f} KB")
log(f"Largest text field    : {max_text_bytes/1024:.1f} KB  ({max_text_url})")
log(f"\nChunks per content page:")
for bucket, count in sorted(chunk_count_dist.items()):
    log(f"  {bucket:15s}: {count} pages")
log(f"\nOutput written to: {OUTPUT_PATH}")
log(f"{'='*50}")
