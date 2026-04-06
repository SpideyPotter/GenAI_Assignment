import json
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

INPUT_PATH = "./tnau/final_documents.jsonl"
CHROMA_DIR = "./chromadb"
BATCH_SIZE = 256   # safe for BGE-large on 3090

# ── Load model ────────────────────────────────────────────
print("Loading BGE-large embedding model...")
embedder = SentenceTransformer(
    "BAAI/bge-large-en-v1.5",
    device="cuda"
)
print("Model loaded.\n")

# ── Init ChromaDB ─────────────────────────────────────────
client     = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_or_create_collection(
    name="tnau_agri",
    metadata={"hnsw:space": "cosine"}
)

already_indexed = collection.count()
print(f"Already indexed: {already_indexed} chunks")

# ── Stream + index ────────────────────────────────────────
batch_ids   = []
batch_texts = []
batch_metas = []

total   = 0
skipped = 0

with open(INPUT_PATH) as f:
    for line in tqdm(f, desc="Indexing", total=52248):
        line = line.strip()
        if not line:
            continue

        chunk = json.loads(line)
        total += 1

        # Skip if already indexed (resume support)
        if total <= already_indexed:
            skipped += 1
            continue

        # ChromaDB metadata must be flat — no lists allowed
        meta = chunk["metadata"]
        flat_meta = {
            "category"  : meta.get("category", "general"),
            "crops"     : ", ".join(meta.get("crops", [])),
            "quality"   : meta.get("quality", ""),
            "has_images": str(meta.get("has_images", False)),
            "page_type" : meta.get("page_type", "content"),
            "chunk_type": chunk.get("chunk_type", "content"),
            "source"    : "tnau",
            "url"       : chunk.get("url", ""),
            "title"     : chunk.get("title", "")[:200],  # ChromaDB has field limits
            "image_files": ", ".join(meta.get("image_files", []))[:500],
        }

        batch_ids.append(chunk["chunk_id"])
        batch_texts.append(chunk["text"])
        batch_metas.append(flat_meta)

        if len(batch_texts) == BATCH_SIZE:
            embeddings = embedder.encode(
                batch_texts,
                normalize_embeddings=True,
                show_progress_bar=False
            ).tolist()
            collection.add(
                ids        = batch_ids,
                documents  = batch_texts,
                embeddings = embeddings,
                metadatas  = batch_metas
            )
            batch_ids   = []
            batch_texts = []
            batch_metas = []

    # Flush remaining batch
    if batch_texts:
        embeddings = embedder.encode(
            batch_texts,
            normalize_embeddings=True,
            show_progress_bar=False
        ).tolist()
        collection.add(
            ids        = batch_ids,
            documents  = batch_texts,
            embeddings = embeddings,
            metadatas  = batch_metas
        )

print(f"\n{'='*50}")
print(f"Total chunks processed : {total}")
print(f"Skipped (already done) : {skipped}")
print(f"Total in index         : {collection.count()}")
print(f"Index saved to         : {CHROMA_DIR}")
print(f"{'='*50}")
