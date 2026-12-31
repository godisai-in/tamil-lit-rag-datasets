"""Evaluation module measuring Recall@K (1, 3, 5, 10) and MRR across retrieval modes.

Optimizations for large corpora (1,330+ Thirukkural couplets):
  - Caps auto-generated smoke-test evaluation at 150 evenly spaced queries (ALL training
    triples are still generated & exported to training_triples.jsonl!)
  - Computes each query's BM25, Vector, and Hybrid ranks in a single pass instead of twice
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .dataset_builder import load_jsonl
from .retriever import HybridRetriever, compute_weighted_rrf_score
from .schema import EvalModeMetrics, ManualEvalQuery, ManualQueryOutcome, TrainingTriple

DEFAULT_AUTO_EVAL_CAP = 150


def load_manual_queries(path: Path) -> List[ManualEvalQuery]:
    """Load hand-written evaluation queries from JSONL."""
    if not path.exists():
        return []
    return [ManualEvalQuery(**row) for row in load_jsonl(path)]


def _sample_evenly(items: List[TrainingTriple], max_items: int) -> List[TrainingTriple]:
    if max_items <= 0 or len(items) <= max_items:
        return items
    step = len(items) / max_items
    return [items[int(i * step)] for i in range(max_items)]


def _compute_metrics_from_ranks(ranks: List[Optional[int]], mode: str) -> EvalModeMetrics:
    n = len(ranks)
    if n == 0:
        return EvalModeMetrics(
            mode=mode,
            num_queries=0,
            recall_at_1=0.0,
            recall_at_3=0.0,
            recall_at_5=0.0,
            recall_at_10=0.0,
            mrr=0.0,
        )

    hits = {1: 0, 3: 0, 5: 0, 10: 0}
    rr_sum = 0.0
    for rank in ranks:
        if rank is not None:
            rr_sum += 1.0 / rank
            for k in hits:
                if rank <= k:
                    hits[k] += 1

    return EvalModeMetrics(
        mode=mode,
        num_queries=n,
        recall_at_1=round(hits[1] / n, 4),
        recall_at_3=round(hits[3] / n, 4),
        recall_at_5=round(hits[5] / n, 4),
        recall_at_10=round(hits[10] / n, 4),
        mrr=round(rr_sum / n, 4),
    )


def _evaluate_pairs_single_pass(
    retriever: HybridRetriever,
    pairs: List[Tuple[str, str]],
) -> Tuple[Dict[str, EvalModeMetrics], List[Dict[str, Optional[int]]], List[Tuple[Optional[int], Optional[str]]]]:
    """Score every query once with BM25 and Vector, then derive Hybrid RRF ranks cleanly."""
    id_to_idx = {r.id: idx for idx, r in enumerate(retriever.records)}
    ranks_by_mode: Dict[str, List[Optional[int]]] = {"bm25": [], "vector": [], "hybrid": []}
    per_query_ranks: List[Dict[str, Optional[int]]] = []
    top_hybrid_hits: List[Tuple[Optional[int], Optional[str]]] = []
    rrf_k = 60

    for query, pos_id in pairs:
        target_idx = id_to_idx.get(pos_id)
        bm25_scores = retriever.bm25.score_all(query)
        vec_scores = retriever.vector.score_all(query)

        bm25_order = sorted(range(len(bm25_scores)), key=lambda i: -bm25_scores[i])
        vec_order = sorted(range(len(vec_scores)), key=lambda i: -vec_scores[i])
        bm25_rank_map = {doc_idx: r for r, doc_idx in enumerate(bm25_order, start=1)}
        vec_rank_map = {doc_idx: r for r, doc_idx in enumerate(vec_order, start=1)}

        hybrid_order = sorted(
            range(len(bm25_scores)),
            key=lambda i: -compute_weighted_rrf_score(
                bm25_score=bm25_scores[i],
                bm25_rank=bm25_rank_map[i],
                vec_rank=vec_rank_map[i],
                rrf_k=rrf_k,
                bm25_weight=retriever.bm25_weight,
                vector_weight=retriever.vector_weight,
            ),
        )
        hybrid_rank_map = {doc_idx: r for r, doc_idx in enumerate(hybrid_order, start=1)}

        def _top10_rank(rmap: Dict[int, int]) -> Optional[int]:
            if target_idx is None:
                return None
            r = rmap[target_idx]
            return r if r <= 10 else None

        br = _top10_rank(bm25_rank_map)
        vr = _top10_rank(vec_rank_map)
        hr = _top10_rank(hybrid_rank_map)

        ranks_by_mode["bm25"].append(br)
        ranks_by_mode["vector"].append(vr)
        ranks_by_mode["hybrid"].append(hr)
        per_query_ranks.append({"bm25": br, "vector": vr, "hybrid": hr})

        if hybrid_order:
            top_rec = retriever.records[hybrid_order[0]]
            top_hybrid_hits.append((top_rec.verse, top_rec.text.split("\n")[0]))
        else:
            top_hybrid_hits.append((None, None))

    metrics = {m: _compute_metrics_from_ranks(ranks_by_mode[m], m) for m in ("bm25", "vector", "hybrid")}
    return metrics, per_query_ranks, top_hybrid_hits


def evaluate_all_modes(
    retriever: HybridRetriever,
    triples: List[TrainingTriple],
    max_queries: int = DEFAULT_AUTO_EVAL_CAP,
) -> Dict[str, EvalModeMetrics]:
    """Compare BM25, Vector, and Hybrid (RRF) on an evenly sampled smoke-test set."""
    sampled = _sample_evenly(triples, max_queries)
    pairs = [(t.query, t.positive_id) for t in sampled]
    metrics, _, _ = _evaluate_pairs_single_pass(retriever, pairs)
    return metrics


def evaluate_manual_suite(
    retriever: HybridRetriever,
    manual_queries: List[ManualEvalQuery],
) -> Tuple[Dict[str, EvalModeMetrics], List[ManualQueryOutcome]]:
    """Evaluate all hand-written queries matching currently indexed works in a single pass."""
    lookup: Dict[Tuple[str, int], str] = {
        (r.work.strip().lower(), r.verse): r.id for r in retriever.records
    }
    matched: List[Tuple[ManualEvalQuery, str]] = []
    for mq in manual_queries:
        key = (mq.work.strip().lower(), mq.verse)
        if key in lookup:
            matched.append((mq, lookup[key]))

    pairs = [(mq.query, pos_id) for mq, pos_id in matched]
    metrics, per_q_ranks, top_hits = _evaluate_pairs_single_pass(retriever, pairs)

    outcomes: List[ManualQueryOutcome] = []
    for (mq, _), rmap, (top_v, top_t) in zip(matched, per_q_ranks, top_hits):
        outcomes.append(
            ManualQueryOutcome(
                id=mq.id,
                query=mq.query,
                style=mq.style,
                expected_work=mq.work,
                expected_verse=mq.verse,
                hybrid_rank=rmap["hybrid"],
                bm25_rank=rmap["bm25"],
                vector_rank=rmap["vector"],
                top_hit_verse=top_v,
                top_hit_text=top_t,
            )
        )

    return metrics, outcomes


def _format_metrics_table(metrics_by_mode: Dict[str, EvalModeMetrics]) -> List[str]:
    lines = [
        "| Mode | Queries | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |",
        "|------|---------|----------|----------|----------|-----------|-----|",
    ]
    for mode in ("bm25", "vector", "hybrid"):
        m = metrics_by_mode[mode]
        lines.append(
            f"| {mode.upper()} | {m.num_queries} | {m.recall_at_1:.4f} | "
            f"{m.recall_at_3:.4f} | {m.recall_at_5:.4f} | {m.recall_at_10:.4f} | {m.mrr:.4f} |"
        )
    return lines


def save_eval_report(
    metrics_by_mode: Dict[str, EvalModeMetrics],
    vector_backend: str,
    json_path: Path,
    md_path: Path,
    manual_metrics: Optional[Dict[str, EvalModeMetrics]] = None,
    manual_outcomes: Optional[List[ManualQueryOutcome]] = None,
) -> None:
    """Export evaluation results as both structured JSON and a readable Markdown report."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "vector_backend": vector_backend,
        "auto_generated_modes": {k: v.model_dump() for k, v in metrics_by_mode.items()},
    }
    if manual_metrics is not None:
        payload["manual_benchmark_modes"] = {k: v.model_dump() for k, v in manual_metrics.items()}
    if manual_outcomes is not None:
        payload["manual_query_outcomes"] = [o.model_dump() for o in manual_outcomes]
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Retrieval Evaluation Report",
        "",
        f"- **Vector backend:** `{vector_backend}`",
        "",
    ]
    if manual_metrics and manual_metrics["hybrid"].num_queries > 0:
        lines.append("## 1. Hand-Written Benchmark (Realistic Tamil / Tanglish / English)")
        lines.append("")
        lines.extend(_format_metrics_table(manual_metrics))
        lines.append("")
    lines.append("## 2. Auto-Generated Smoke Test (Template Queries, capped at 150 evenly sampled)")
    lines.append("")
    lines.extend(_format_metrics_table(metrics_by_mode))
    lines.append("")
    lines.append(
        "> *Note: Auto-generated queries reuse commentary wording and are meant only as a smoke test. "
        "Use the hand-written benchmark above to make real embedding/fine-tuning decisions.*"
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
