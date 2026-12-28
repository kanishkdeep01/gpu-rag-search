# GPU RAG Search

A containerized Retrieval-Augmented Generation (RAG) service over PyTorch technical documentation, combining dense semantic search (`SentenceTransformers` + `FAISS`) with citation-grounded answers via the Google Gemini API and `FastAPI`.

## Architecture

```text
PyTorch Docs (.md / .rst)
        │
        ▼
  chunking.py ──► build_index.py ──► data/index.faiss + data/chunks.jsonl
                                                    │
User Query ──► FastAPI (/ask) ──► Retriever (all-MiniLM-L6-v2 + FAISS)
                                                    │ top-k chunks
                                                    ▼
                                      Gemini API (google-genai)
                                                    │
                                                    ▼
                              Grounded Answer + Inline [chunk_id] Citations
```

## Key Features

* **Semantic Retrieval:** Encodes queries with `all-MiniLM-L6-v2` and retrieves top-$k$ passages from a local `FAISS` index.
* **Strict Grounding & Citations:** Prompts Gemini to answer strictly from retrieved chunks with inline `[chunk_id]` citations and explicitly note when the excerpts lack sufficient context.
* **Production API Design:** Loads embeddings and the FAISS index once at startup via FastAPI's `lifespan` hook, validates payloads with Pydantic, and exposes interactive OpenAPI docs at `/docs`.
* **Slim CPU Container:** Uses a `python:3.12-slim` image with CPU-only PyTorch wheels to keep builds fast and avoid multi-GB CUDA dependencies during serving.

## Project Structure

```text
gpu-rag-search/
├── app/
│   ├── download_docs.py   # Fetch raw PyTorch documentation files
│   ├── chunking.py        # Split documents into indexed text chunks
│   ├── build_index.py     # Generate embeddings and write FAISS index + chunks.jsonl
│   ├── retriever.py       # Semantic search interface over FAISS
│   ├── rag.py             # Grounded Gemini Q&A pipeline with citations
│   └── main.py            # FastAPI application (/health, /ask)
├── data/
│   ├── index.faiss        # Serialized FAISS vector index
│   └── chunks.jsonl       # Chunk text and source metadata
├── tests/                 # Evaluation and unit tests
├── Dockerfile
├── .dockerignore
└── requirements.txt
```

## Quickstart

### 1. Configure Environment

Create a `.env` file in the repository root (excluded from Git and Docker builds):

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 2. Run with Docker (Recommended)

```bash
docker build -t gpu-rag-search .
docker run --rm -p 8000:8000 --env-file .env gpu-rag-search
```

*(Optional)* Mount your local Hugging Face cache to skip re-downloading `all-MiniLM-L6-v2` on container restarts:

```bash
docker run --rm -p 8000:8000 --env-file .env \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  gpu-rag-search
```

### 3. Run Locally (`uv`)

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

# (Optional) Rebuild the local index from scratch
python -m app.download_docs
python -m app.build_index

# Start the API server
uvicorn app.main:app --reload
```

Open interactive Swagger UI at `http://127.0.0.1:8000/docs`.

## API Usage

### `GET /health`

```bash
curl [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
```

```json
{"status": "ok", "ready": true}
```

### `POST /ask`

```bash
curl -X POST [http://127.0.0.1:8000/ask](http://127.0.0.1:8000/ask) \
  -H "Content-Type: application/json" \
  -d '{"question": "How does the CUDA caching allocator manage GPU memory?", "top_k": 4}'
```

```json
{
  "question": "How does the CUDA caching allocator manage GPU memory?",
  "answer": "Based on the provided documentation, the CUDA caching allocator manages GPU memory in the following ways:\n\n* **Fast deallocation and caching:** It provides fast memory deallocation without device synchronizations, though unused memory managed by the allocator will still appear as used in `nvidia-smi` [cuda.md::23].\n* **Allocator backends:** It supports a `native` implementation (the default) and `cudaMallocAsync` (requires CUDA 11.4 or newer) [cuda.md::25].\n* **Garbage collection:** In the `native` backend, `garbage_collection_threshold` actively reclaims old, unused GPU memory blocks when capacity usage exceeds the threshold [cuda.md::29].",
  "sources": [
    {"chunk_id": "cuda.md::23", "source": "cuda.md", "score": 0.6967},
    {"chunk_id": "cuda.md::29", "source": "cuda.md", "score": 0.6639},
    {"chunk_id": "cuda.md::25", "source": "cuda.md", "score": 0.6549},
    {"chunk_id": "hip.rst::4", "source": "hip.rst", "score": 0.6494}
  ]
}
```

## Roadmap

* [x] **Milestone 1:** Document ingestion, FAISS semantic index, grounded Gemini RAG pipeline, FastAPI service, and slim CPU Docker container.
* [ ] **Milestone 2:** Section-aware chunking improvements, automated retrieval/citation evaluation suite (`Recall@K`), hybrid search / reranking benchmarks, and GPU-accelerated indexing/retrieval profiling.