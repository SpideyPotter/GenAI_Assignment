import json
import hashlib
import sys

INPUT_PATH  = "combined/processed_combined.jsonl"
OUTPUT_PATH = "combined/chunked_combined.jsonl"

CHUNK_SIZE    = 400
CHUNK_OVERLAP = 50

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
        next_start = end - overlap
        # Guard: always advance at least 1 word to prevent infinite loops
        # when sentence-boundary adjustment shrinks `end` too aggressively.
        start = max(next_start, start + 1)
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

# ── Streaming JSON reader (handles embedded newlines in values) ───

def iter_json_records(path):
    """
    Yield parsed JSON objects from a file that may contain embedded
    literal newlines inside string values (i.e. not strict JSONL).
    Uses raw_decode to consume one object at a time from the buffer.
    """
    decoder = json.JSONDecoder()
    READ_SIZE = 256 * 1024  # 256 KB read buffer

    with open(path, "r", encoding="utf-8") as f:
        buf = ""
        pos = 0
        while True:
            # Refill buffer when running low
            if pos > len(buf) // 2:
                buf = buf[pos:]
                pos = 0

            chunk = f.read(READ_SIZE)
            if chunk:
                buf += chunk

            # Skip leading whitespace / blank separators
            while pos < len(buf) and buf[pos] in " \t\n\r":
                pos += 1

            if pos >= len(buf):
                if not chunk:   # EOF and nothing left
                    break
                continue        # need more data

            try:
                obj, offset = decoder.raw_decode(buf, pos)
                pos = offset
                yield obj
            except json.JSONDecodeError:
                if not chunk:   # EOF — remaining buf is garbage
                    break
                # Incomplete object: read more data
                continue

# ── Main — streaming, one record at a time ────────────────

total_chunks     = 0
nav_kept         = 0
content_chunked  = 0
chunk_count_dist = {}
input_count      = 0

with open(OUTPUT_PATH, "w") as out_f:
    for record in iter_json_records(INPUT_PATH):
        input_count += 1
        quality     = record["metadata"]["quality"]
        text        = record.get("text", "").strip()

        if quality in ("nav_only", "medium"):
            # Keep short pages whole — splitting them produces tiny, low-context chunks
            body = record.get("title", "") if quality == "nav_only" else ""
            whole_text = (body + "\n\n" + text).strip() if body else text
            if not whole_text:
                continue
            chunk_type = "nav" if quality == "nav_only" else "medium"
            chunk = make_chunk_record(whole_text, 0, 1, record, chunk_type)
            out_f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            nav_kept     += 1
            total_chunks += 1

        else:
            if not text:
                continue
            chunks = split_into_chunks(text, CHUNK_SIZE, CHUNK_OVERLAP)
            for i, chunk_text in enumerate(chunks):
                chunk = make_chunk_record(chunk_text, i, len(chunks), record, "content")
                out_f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                total_chunks += 1
            content_chunked += 1
            n = len(chunks)
            bucket = (
                "1 chunk"     if n == 1  else
                "2-5 chunks"  if n <= 5  else
                "6-10 chunks" if n <= 10 else
                "10+ chunks"
            )
            chunk_count_dist[bucket] = chunk_count_dist.get(bucket, 0) + 1

        # Progress every 500 records
        if input_count % 500 == 0:
            print(f"  processed {input_count} records, {total_chunks} chunks so far...",
                  flush=True)

print(f"\n{'='*50}")
print(f"INPUT RECORDS         : {input_count}")
print(f"Content pages chunked : {content_chunked}")
print(f"Nav pages kept whole  : {nav_kept}")
print(f"TOTAL CHUNKS OUTPUT   : {total_chunks}")
print(f"\nChunks per content page:")
for bucket, count in sorted(chunk_count_dist.items()):
    print(f"  {bucket:15s}: {count} pages")
print(f"\nOutput written to: {OUTPUT_PATH}")
print(f"{'='*50}")