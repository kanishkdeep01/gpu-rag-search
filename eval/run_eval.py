import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.rag import RAGPipeline
from app.retriever import Retriever

BENCHMARK_PATH = Path("eval/benchmark.jsonl")
RAW_DIR = Path("data/raw")
CHUNKS_PATH = Path("data/chunks.jsonl")
RESULTS_DIR = Path("eval/results")

CITATION_RE = re.compile(r"\[([^\[\]\s]+::\d+)\]")
REFUSAL_PATTERNS = [
    r"\bdo(?:es)? not cover\b",
    r"\bnot covered\b",
    r"\bdo(?:es)? not contain enough information\b",
    r"\bdo(?:es)? not provide(?: enough)? information\b",
    r"\bnot (?:mentioned|specified|described|found|included) in the (?:provided )?(?:docs|documentation|context|excerpts)\b",
    r"\bprovided (?:docs|documentation|context|excerpts) do(?:es)? not\b",
    r"\bno information (?:about|on|regarding)\b",
    r"\bcannot (?:be answered|answer)\b",
    r"\binsufficient information\b",
]
REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)


def load_benchmark(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_strict_hit(hit: dict, item: dict) -> bool:
    if hit["source"] not in item["expected_sources"]:
        return False
    terms = item.get("required_any_terms", [])
    if not terms:
        return True
    text_lower = hit["text"].lower()
    return any(t.lower() in text_lower for t in terms)


def is_source_hit(hit: dict, item: dict) -> bool:
    return hit["source"] in item["expected_sources"]


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL_RE.search(answer or ""))


def verify_corpus(items: list[dict]) -> int:
    raw_texts = {
        p.name: p.read_text(encoding="utf-8", errors="ignore").lower()
        for p in RAW_DIR.iterdir()
        if p.is_file()
    }
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]

    issues = 0
    print("=== Verifying Benchmark Against Local Corpus ===")
    for item in items:
        if item["category"] == "unanswerable":
            for term in item.get("forbidden_corpus_terms", []):
                found_in = [
                    name for name, txt in raw_texts.items() if term.lower() in txt
                ]
                if found_in:
                    issues += 1
                    print(
                        f"  [WARN] Unanswerable {item['id']} term '{term}' found in: {found_in}"
                    )
        else:
            missing_src = [s for s in item["expected_sources"] if s not in raw_texts]
            if missing_src:
                issues += 1
                print(f"  [FAIL] {item['id']} missing raw files: {missing_src}")
                continue
            raw_match = any(
                term.lower() in raw_texts[src]
                for src in item["expected_sources"]
                for term in item["required_any_terms"]
            )
            matching_chunks = [c["chunk_id"] for c in chunks if is_strict_hit(c, item)]
            if not raw_match or not matching_chunks:
                issues += 1
                print(
                    f"  [FAIL] {item['id']} ({item['expected_sources']}): "
                    f"raw_match={raw_match}, matching_chunks={len(matching_chunks)}"
                )
            else:
                print(
                    f"  [OK]   {item['id']} ({item['category']:10s}): "
                    f"{len(matching_chunks):2d} matching chunks in {item['expected_sources']}"
                )

    print(f"\nVerification finished: {issues} issue(s) across {len(items)} items.")
    return issues


def compute_retrieval_metrics(
    records: list[dict], k_primary: int = 4, k_wide: int = 10
) -> dict:
    def agg(sub: list[dict]) -> dict:
        if not sub:
            return {}
        n = len(sub)
        return {
            "count": n,
            f"recall@{k_primary}": round(sum(r["strict_hit_k"] for r in sub) / n, 4),
            f"source_recall@{k_primary}": round(
                sum(r["source_hit_k"] for r in sub) / n, 4
            ),
            f"recall@{k_wide}": round(sum(r["strict_hit_wide"] for r in sub) / n, 4),
            f"mrr@{k_primary}": round(sum(r["mrr_k"] for r in sub) / n, 4),
            f"mrr@{k_wide}": round(sum(r["mrr_wide"] for r in sub) / n, 4),
            f"precision@{k_primary}": round(sum(r["precision_k"] for r in sub) / n, 4),
        }

    answerable = [r for r in records if r["category"] != "unanswerable"]
    by_cat = defaultdict(list)
    for r in answerable:
        by_cat[r["category"]].append(r)

    ret_lat = [r["retrieval_ms"] for r in records]
    return {
        "overall_answerable": agg(answerable),
        "by_category": {cat: agg(rows) for cat, rows in sorted(by_cat.items())},
        "retrieval_latency_ms": {
            "p50": round(float(np.percentile(ret_lat, 50)), 2),
            "p95": round(float(np.percentile(ret_lat, 95)), 2),
            "mean": round(float(np.mean(ret_lat)), 2),
        },
    }


def compute_rag_metrics(records: list[dict]) -> dict:
    ans = [r for r in records if r["category"] != "unanswerable" and "answer" in r]
    unans = [r for r in records if r["category"] == "unanswerable" and "answer" in r]
    errors = [r for r in records if "error" in r]
    e2e_lat = [r["e2e_ms"] for r in records if "answer" in r and "e2e_ms" in r]

    answered_non_refused = [r for r in ans if not r["refused"]]
    valid_cit = [r for r in answered_non_refused if r["citations_valid"]]

    return {
        "error_count": len(errors),
        "unanswerable_count": len(unans),
        "abstention_rate": round(sum(r["refused"] for r in unans) / len(unans), 4)
        if unans
        else 0.0,
        "answerable_count": len(ans),
        "false_abstention_rate": round(sum(r["refused"] for r in ans) / len(ans), 4)
        if ans
        else 0.0,
        "valid_citation_rate": round(len(valid_cit) / len(answered_non_refused), 4)
        if answered_non_refused
        else 0.0,
        "e2e_latency_ms": {
            "p50": round(float(np.percentile(e2e_lat, 50)), 2),
            "p95": round(float(np.percentile(e2e_lat, 95)), 2),
            "mean": round(float(np.mean(e2e_lat)), 2),
        }
        if e2e_lat
        else {},
    }


def save_checkpoint(
    out_path: Path,
    run_name: str,
    mode: str,
    k_primary: int,
    k_wide: int,
    records: list[dict],
) -> dict:
    summary = {
        "run_name": run_name,
        "mode": mode,
        "k_primary": k_primary,
        "k_wide": k_wide,
        "retrieval": compute_retrieval_metrics(
            records, k_primary=k_primary, k_wide=k_wide
        ),
    }
    if mode == "full":
        summary["rag"] = compute_rag_metrics(records)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2),
        encoding="utf-8",
    )
    return summary


def run_eval(
    run_name: str,
    mode: str,
    k_primary: int,
    k_wide: int,
    sleep_sec: float,
    resume: bool,
    retries: int,
) -> None:
    items = load_benchmark(BENCHMARK_PATH)
    out_path = RESULTS_DIR / f"{run_name}.json"

    prev_by_id: dict[str, dict] = {}
    if resume and out_path.exists():
        prev_data = json.loads(out_path.read_text(encoding="utf-8"))
        for r in prev_data.get("records", []):
            if "answer" in r and "error" not in r:
                prev_by_id[r["id"]] = r
        print(f"Resuming {run_name}: reusing {len(prev_by_id)} completed LLM answers.")

    retriever = Retriever()
    rag = RAGPipeline(retriever=retriever) if mode == "full" else None

    # Warmup retrieval to avoid first-call cold start in p95
    _ = retriever.search("CUDA memory allocator warmup", top_k=k_wide)

    records: list[dict] = []
    total = len(items)
    for idx, item in enumerate(items, start=1):
        q = item["question"]
        t0 = time.perf_counter()
        hits = retriever.search(q, top_k=k_wide)
        ret_ms = (time.perf_counter() - t0) * 1000.0

        top_k_hits = hits[:k_primary]
        rec: dict = {
            "id": item["id"],
            "category": item["category"],
            "question": q,
            "expected_sources": item["expected_sources"],
            "retrieval_ms": round(ret_ms, 2),
            "top_k_chunk_ids": [h["chunk_id"] for h in top_k_hits],
            "top_k_scores": [round(h["score"], 4) for h in top_k_hits],
        }

        if item["category"] != "unanswerable":
            strict_flags_wide = [is_strict_hit(h, item) for h in hits]
            strict_flags_k = strict_flags_wide[:k_primary]
            source_flags_k = [is_source_hit(h, item) for h in top_k_hits]

            first_k = next((i + 1 for i, ok in enumerate(strict_flags_k) if ok), None)
            first_wide = next(
                (i + 1 for i, ok in enumerate(strict_flags_wide) if ok), None
            )

            rec["strict_hit_k"] = int(any(strict_flags_k))
            rec["source_hit_k"] = int(any(source_flags_k))
            rec["strict_hit_wide"] = int(any(strict_flags_wide))
            rec["mrr_k"] = (1.0 / first_k) if first_k else 0.0
            rec["mrr_wide"] = (1.0 / first_wide) if first_wide else 0.0
            rec["precision_k"] = sum(strict_flags_k) / k_primary

        if mode == "full" and rag is not None:
            if item["id"] in prev_by_id:
                prev = prev_by_id[item["id"]]
                for key in ("e2e_ms", "answer", "refused", "cited_ids", "citations_valid"):
                    rec[key] = prev[key]
                print(
                    f"[{idx:02d}/{total}] {item['id']} ({item['category']}) ... CACHED | "
                    f"refused={rec['refused']} | valid_cit={rec['citations_valid']}",
                    flush=True,
                )
            else:
                print(
                    f"[{idx:02d}/{total}] {item['id']} ({item['category']}) ...",
                    end=" ",
                    flush=True,
                )
                last_err = None
                for attempt in range(retries + 1):
                    t1 = time.perf_counter()
                    try:
                        res = rag.ask(q, top_k=k_primary)
                        e2e_ms = (time.perf_counter() - t1) * 1000.0

                        answer = res["answer"] or ""
                        retrieved_ids = {s["chunk_id"] for s in res["sources"]}
                        cited_ids = CITATION_RE.findall(answer)
                        citations_valid = bool(cited_ids) and all(
                            cid in retrieved_ids for cid in cited_ids
                        )

                        rec["e2e_ms"] = round(e2e_ms, 2)
                        rec["answer"] = answer
                        rec["refused"] = is_refusal(answer)
                        rec["cited_ids"] = cited_ids
                        rec["citations_valid"] = citations_valid
                        last_err = None
                        print(
                            f"{e2e_ms:.0f}ms | refused={rec['refused']} | valid_cit={citations_valid}",
                            flush=True,
                        )
                        break
                    except Exception as exc:
                        e2e_ms = (time.perf_counter() - t1) * 1000.0
                        last_err = f"{type(exc).__name__}: {exc}"
                        if attempt < retries:
                            print(f"retry({attempt + 1})...", end=" ", flush=True)
                            time.sleep(2.0)
                        else:
                            rec["e2e_ms"] = round(e2e_ms, 2)
                            rec["error"] = last_err
                            print(f"ERROR after {e2e_ms:.0f}ms -> {last_err}", flush=True)

                if sleep_sec > 0:
                    time.sleep(sleep_sec)

        records.append(rec)
        if mode == "full":
            save_checkpoint(out_path, run_name, mode, k_primary, k_wide, records)

    summary = save_checkpoint(out_path, run_name, mode, k_primary, k_wide, records)

    ret = summary["retrieval"]
    ov = ret["overall_answerable"]
    print(f"\n=== Benchmark Summary: {run_name} ({mode}) ===")
    print(
        f"| Split | N | Recall@{k_primary} | SrcRecall@{k_primary} | Recall@{k_wide} | MRR@{k_primary} | Prec@{k_primary} |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    print(
        f"| **All Answerable** | {ov['count']} | {ov[f'recall@{k_primary}']:.3f} | "
        f"{ov[f'source_recall@{k_primary}']:.3f} | {ov[f'recall@{k_wide}']:.3f} | "
        f"{ov[f'mrr@{k_primary}']:.3f} | {ov[f'precision@{k_primary}']:.3f} |"
    )
    for cat, m in ret["by_category"].items():
        print(
            f"| {cat} | {m['count']} | {m[f'recall@{k_primary}']:.3f} | "
            f"{m[f'source_recall@{k_primary}']:.3f} | {m[f'recall@{k_wide}']:.3f} | "
            f"{m[f'mrr@{k_primary}']:.3f} | {m[f'precision@{k_primary}']:.3f} |"
        )

    lat = ret["retrieval_latency_ms"]
    print(
        f"\nRetrieval Latency (ms): p50={lat['p50']} | p95={lat['p95']} | mean={lat['mean']}"
    )

    if mode == "full":
        rg = summary["rag"]
        elat = rg["e2e_latency_ms"]
        print(
            f"RAG Quality: Abstention={rg['abstention_rate']:.3f} ({rg['unanswerable_count']} unans) | "
            f"False-Abstention={rg['false_abstention_rate']:.3f} ({rg['answerable_count']} ans) | "
            f"Valid-Citations={rg['valid_citation_rate']:.3f} | "
            f"Errors={rg['error_count']}"
        )
        if elat:
            print(
                f"End-to-End Latency (ms): p50={elat['p50']} | p95={elat['p95']} | mean={elat['mean']}"
            )

    misses = [
        r for r in records if r["category"] != "unanswerable" and r["strict_hit_k"] == 0
    ]
    if misses:
        print(f"\n--- Retrieval Misses at @{k_primary} ({len(misses)}) ---")
        for m in misses:
            print(
                f"  [{m['id']} | {m['category']}] expected={m['expected_sources']} "
                f"got={m['top_k_chunk_ids']}"
            )

    if mode == "full":
        bad_unans = [
            r
            for r in records
            if r["category"] == "unanswerable" and "answer" in r and not r["refused"]
        ]
        if bad_unans:
            print(f"\n--- Missed Abstentions ({len(bad_unans)}) ---")
            for b in bad_unans:
                preview = b["answer"][:160].replace("\n", " ")
                print(f"  [{b['id']}] {preview}...")

        false_abs = [
            r
            for r in records
            if r["category"] != "unanswerable" and "answer" in r and r["refused"]
        ]
        if false_abs:
            print(f"\n--- False Abstentions ({len(false_abs)}) ---")
            for f in false_abs:
                preview = f["answer"][:160].replace("\n", " ")
                print(f"  [{f['id']}] {preview}...")

    print(f"\nSaved full results to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run gpu-rag-search benchmark")
    parser.add_argument("--verify-corpus", action="store_true")
    parser.add_argument("--run-name", default="m1_baseline")
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--k-primary", type=int, default=4)
    parser.add_argument("--k-wide", type=int, default=10)
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--resume", action="store_true", help="Reuse completed LLM answers from existing results file")
    parser.add_argument("--retries", type=int, default=1, help="Retries per failed LLM call")
    args = parser.parse_args()

    if args.verify_corpus:
        issues = verify_corpus(load_benchmark(BENCHMARK_PATH))
        sys.exit(1 if issues else 0)

    run_eval(
        run_name=args.run_name,
        mode=args.mode,
        k_primary=args.k_primary,
        k_wide=args.k_wide,
        sleep_sec=args.sleep,
        resume=args.resume,
        retries=args.retries,
    )


if __name__ == "__main__":
    main()