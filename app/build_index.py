import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("data/chunks.jsonl")
INDEX_PATH = Path("data/index.faiss")
MODEL_NAME = "all-MiniLM-L6-v2"


def load_chunks(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_for_indexing(chunk: dict) -> str:
    heading = chunk.get("heading", "").strip()
    if heading:
        return f"{chunk['source']} | {heading}\n\n{chunk['text']}"
    return f"{chunk['source']}\n\n{chunk['text']}"


def main() -> None:
    chunks = load_chunks(CHUNKS_PATH)
    texts = [format_for_indexing(chunk) for chunk in chunks]
    print(f"Loaded {len(texts)} chunks. Encoding with {MODEL_NAME}...")

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.ascontiguousarray(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))
    print(f"Saved FAISS index: ntotal={index.ntotal}, dim={index.d} -> {INDEX_PATH}")


if __name__ == "__main__":
    main()