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

- **Semantic Retrieval:** Encodes queries with `all-MiniLM-L6-v2` (384-d normalized vectors) and retrieves top-$k$ passages from a local `FAISS` (`IndexFlatIP`) index.
- **Strict Grounding & Citations:** Prompts Gemini to answer strictly from retrieved chunks with inline `[chunk_id]` citations and abstain when the provided excerpts lack sufficient context.
- **Stratified Evaluation Harness:** Benchmarks retrieval (`Recall@4`, `Recall@10`, `MRR@4`, `Precision@4`, p95 latency) and end-to-end RAG quality (abstention, false abstention, citation validity) across 27 conceptual, exact-flag, and unanswerable queries.
- **Production API Design:** Loads models and indexes once at startup via FastAPI's `lifespan` hook, validates payloads with Pydantic, and exposes interactive OpenAPI docs at `/docs`.
- **Slim CPU Container:** Uses a `python:3.12-slim` image with CPU-only PyTorch wheels to keep builds fast and avoid multi-GB CUDA dependencies during serving.

## Evaluation & Optimization Benchmarks

Evaluated on a fixed 27-question stratified benchmark (`eval/benchmark.jsonl`) over 26 PyTorch technical notes:
- **10 Conceptual** queries (architecture & mechanics across AMP, CUDA, Autograd, DDP, Multiprocessing, etc.)
- **10 Exact-Flag** queries (rare env vars & API flags like `expandable_segments`, `PYTORCH_NO_HIP_MEMORY_CACHING`, `TORCH_FORCE_WEIGHTS_ONLY_LOAD`)
- **7 Unanswerable** queries (out-of-corpus PyTorch/GPU topics used to test abstention)

Relevance is anchored on `(expected_source, required_term)` pairs rather than Milestone 1 `chunk_id`s so scores remain directly comparable across chunking changes.

### Retrieval Ablation (Top-$k = 4$, Candidate Pool $= 10$)

| Pipeline Stage | Recall@4 (All) | Recall@4 (`exact_flag`) | Recall@10 (All) | MRR@4 (All) | MRR@4 (`exact_flag`) | Prec@4 | Retrieval p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M1 Baseline** (150w fixed + FAISS) | 0.950 | 0.900 | 1.000 | 0.842 | 0.733 | 0.438 | 4.57 |
| **+ Step 2:** Structure-Aware Chunking | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **+ Step 3:** Hybrid BM25 + FAISS (RRF) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **+ Step 4:** Cross-Encoder Reranker | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### End-to-End RAG Quality (`top_k = 4`)

| Pipeline Stage | Abstention Rate (7 unans) | False-Abstention Rate (20 ans) | Valid Citation Rate | E2E p50 (ms) | E2E p95 (ms) |
|---|---:|---:|---:|---:|---:|
| **M1 Baseline** | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **M2 Final** | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### Baseline Error Analysis (Why Milestone 2 Is Needed)

1. **Dense Semantic Noise Across Similar Hardware Docs:** On exact-flag queries, dense-only `MRR@4` drops to `0.733` (`Prec@4 = 0.275`). For example, querying AMD ROCm's `PYTORCH_NO_HIP_MEMORY_CACHING` (`f05`) returns `['hip.rst::16', 'cuda.md::29', 'cuda.md::55', 'hip.rst::20']`—two NVIDIA CUDA chunks crowd out the exact ROCm flag passage.
2. **Mid-Sentence Chunk Cutoffs & Missing Section Context:** Naive fixed-word splitting (`text.split()`) flattens Markdown/RST headings and code blocks, stripping parent section titles (e.g., `HIP (ROCm) semantics > Memory management` vs. `CUDA semantics > Memory management`).

### Running the Benchmark

```bash
# Verify benchmark anchors against your local data/raw/ and data/chunks.jsonl
python eval/run_eval.py --verify-corpus

# Fast retrieval-only benchmark (<1s, no API calls)
python eval/run_eval.py --run-name m1_baseline_retrieval --mode retrieval

# Full end-to-end RAG benchmark (abstention, citation validity, e2e latency)
python eval/run_eval.py --run-name m1_baseline_full --mode full --sleep 0.5
```

## Project Structure

```text
gpu-rag-search/
├── app/
│   ├── download_docs.py   # Fetch raw PyTorch documentation notes (.md/.rst)
│   ├── chunking.py        # Split documents into indexed text chunks
│   ├── build_index.py     # Generate embeddings and write FAISS index
│   ├── retriever.py       # Retrieval interface over FAISS (+ hybrid/reranking in M2)
│   ├── rag.py             # Grounded Gemini Q&A pipeline with inline citations
│   └── main.py            # FastAPI application (/health, /ask)
├── eval/
│   ├── benchmark.jsonl    # 27-question stratified evaluation set
│   ├── run_eval.py        # Retrieval & end-to-end RAG evaluation harness
│   └── results/           # Saved JSON metrics per pipeline stage
├── data/
│   ├── index.faiss        # Serialized FAISS vector index
│   └── chunks.jsonl       # Chunk text, heading, and source metadata
├── tests/                 # Unit and integration tests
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

*(Optional)* Mount your local Hugging Face cache to skip re-downloading models on container restarts:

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
python -m app.chunking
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

*(Note: In the M1 baseline response above, `hip.rst::4` leaks into a CUDA query—one of the exact dense-retrieval failure modes addressed in Milestone 2.)*

## Roadmap

- [x] **Milestone 1:** Document ingestion, FAISS semantic index, grounded Gemini RAG pipeline, FastAPI service, and slim CPU Docker container.
- [ ] **Milestone 2 (In Progress):**
  - [x] Stratified 27-question evaluation benchmark & automated harness (`Recall@k`, `MRR@k`, `Precision@k`, abstention, citation validity, p95 latency)
  - [ ] Structure-aware Markdown/RST chunking with sentence-safe overlap and heading breadcrumbs
  - [ ] Hybrid search (`BM25` + `FAISS`) fused with Reciprocal Rank Fusion (RRF)
  - [ ] Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L6-v2`) over top candidates
- [ ] **Milestone 3:** Custom C++/CUDA vector search engine (exact, IVF, PQ) benchmarked against FAISS CPU/GPU and swapped into the retrieval layer.