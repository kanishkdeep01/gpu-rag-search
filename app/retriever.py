import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_PATH = Path("data/index.faiss")
CHUNKS_PATH = Path("data/chunks.jsonl")
MODEL_NAME = "all-MiniLM-L6-v2"


def load_chunks(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class Retriever:
    def __init__(
        self,
        index_path: Path = INDEX_PATH,
        chunks_path: Path = CHUNKS_PATH,
        model_name: str = MODEL_NAME,
    ) -> None:
        self.index = faiss.read_index(str(index_path))
        self.chunks = load_chunks(chunks_path)
        self.model = SentenceTransformer(model_name)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_vec = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )
        query_vec = np.ascontiguousarray(query_vec, dtype="float32")

        scores, indices = self.index.search(query_vec, top_k)

        results: list[dict] = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            results.append(
                {
                    "score": float(score),
                    "chunk_id": chunk["chunk_id"],
                    "source": chunk["source"],
                    "text": chunk["text"],
                }
            )

        return results


if __name__ == "__main__":
    retriever = Retriever()
    test_queries = [
        "How does GradScaler prevent float16 gradient underflow?",
        "How do I make PyTorch results reproducible?",
        "How does the CUDA caching allocator manage GPU memory?",
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        for rank, hit in enumerate(retriever.search(q, top_k=3), start=1):
            preview = hit["text"][:140].replace("\n", " ")
            print(f"  {rank}. [{hit['score']:.4f}] {hit['chunk_id']} -> {preview}...")