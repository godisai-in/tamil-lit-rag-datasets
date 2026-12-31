"""Fine-tune an embedding model on Tamil training triples and compare with baseline.

Supports two backends:
1. ``sentence-transformers``: Full contrastive fine-tuning of a Hugging Face
   multilingual model (e.g. ``intfloat/multilingual-e5-small``) with
   ``MultipleNegativesRankingLoss``.
2. ``torch-projection``: Lightweight PyTorch residual projection head trained
   with InfoNCE / multiple-negatives ranking loss on top of any base embedder
   (works offline with only PyTorch + NumPy + scikit-learn).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tamil_lit_rag.chunker import chunk_work_file
from tamil_lit_rag.evaluate import (
    EvalSummary,
    compare_modes,
    load_eval_questions,
)
from tamil_lit_rag.retrieval import (
    CharNgramEmbedder,
    Embedder,
    HybridRetriever,
    SentenceTransformerEmbedder,
)
from tamil_lit_rag.schema import VerseRecord, load_records_jsonl
from tamil_lit_rag.triples import TrainingTriple, generate_triples, load_triples_jsonl

FinetuneBackend = Literal["torch-projection", "sentence-transformers"]


@dataclass(frozen=True)
class TrainingRow:
    """Single (anchor, positive, negative) triplet for contrastive training."""

    query: str
    positive: str
    negative: str


def triples_to_training_rows(
    triples: Sequence[TrainingTriple],
    *,
    e5_prefixes: bool = False,
) -> list[TrainingRow]:
    """Expand TrainingTriple records into individual (query, positive, negative) rows."""
    rows: list[TrainingRow] = []
    q_prefix = "query: " if e5_prefixes else ""
    p_prefix = "passage: " if e5_prefixes else ""

    for triple in triples:
        for neg in triple.hard_negatives:
            rows.append(
                TrainingRow(
                    query=f"{q_prefix}{triple.query}",
                    positive=f"{p_prefix}{triple.positive}",
                    negative=f"{p_prefix}{neg}",
                )
            )
    return rows


class ContrastiveProjectionEmbedder:
    """PyTorch residual linear adapter fine-tuned with contrastive InfoNCE loss.

    Starts as an identity mapping on top of *base_embedder* and learns a small
    low-rank/linear projection to pull Tamil queries closer to their positive
    verses and away from hard negatives.
    """

    def __init__(
        self,
        base_embedder: Embedder,
        *,
        epochs: int = 40,
        lr: float = 1e-2,
        temperature: float = 0.07,
        seed: int = 42,
    ) -> None:
        self.base_embedder = base_embedder
        self.epochs = epochs
        self.lr = lr
        self.temperature = temperature
        self.seed = seed
        self._layer: nn.Linear | None = None
        self.loss_history: list[float] = []

    def fit(self, passages: Sequence[str]) -> None:
        # Base embedder is already fitted before contrastive fine-tuning.
        return None

    def train_on_triples(
        self,
        corpus_passages: Sequence[str],
        triples: Sequence[TrainingTriple],
    ) -> list[float]:
        """Fit the base embedder on *corpus_passages* and fine-tune the projection head."""
        rows = triples_to_training_rows(triples, e5_prefixes=False)
        if not rows:
            raise ValueError("Cannot fine-tune on an empty set of training triples.")

        self.base_embedder.fit(corpus_passages)

        q_vecs = np.stack([self.base_embedder.encode_query(r.query) for r in rows])
        p_vecs = self.base_embedder.encode_passages([r.positive for r in rows])
        n_vecs = self.base_embedder.encode_passages([r.negative for r in rows])

        dim = int(p_vecs.shape[1])
        torch.manual_seed(self.seed)
        layer = nn.Linear(dim, dim, bias=False)
        # Initialise near identity so the adapter starts at baseline quality
        with torch.no_grad():
            layer.weight.copy_(torch.eye(dim))

        q_t = torch.from_numpy(q_vecs).float()
        p_t = torch.from_numpy(p_vecs).float()
        n_t = torch.from_numpy(n_vecs).float()

        optimizer = torch.optim.AdamW(layer.parameters(), lr=self.lr, weight_decay=1e-3)
        self.loss_history = []

        layer.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            q_out = F.normalize(layer(q_t), p=2, dim=-1)
            p_out = F.normalize(layer(p_t), p=2, dim=-1)
            n_out = F.normalize(layer(n_t), p=2, dim=-1)

            # In-batch positives + explicit hard negatives (InfoNCE / MNRL)
            pos_logits = (q_out @ p_out.T) / self.temperature
            hard_neg_logits = (q_out * n_out).sum(dim=-1, keepdim=True) / self.temperature
            logits = torch.cat([pos_logits, hard_neg_logits], dim=1)
            labels = torch.arange(len(rows), dtype=torch.long)

            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            self.loss_history.append(float(loss.item()))

        layer.eval()
        self._layer = layer
        return self.loss_history

    def _project(self, array: np.ndarray) -> np.ndarray:
        if self._layer is None:
            raise RuntimeError("Call train_on_triples() before encoding.")
        with torch.no_grad():
            tensor = torch.from_numpy(array).float()
            out = F.normalize(self._layer(tensor), p=2, dim=-1)
            return out.cpu().numpy().astype(np.float32)

    def encode_passages(self, passages: Sequence[str]) -> np.ndarray:
        return self._project(self.base_embedder.encode_passages(passages))

    def encode_query(self, query: str) -> np.ndarray:
        q_vec = self.base_embedder.encode_query(query)[None, :]
        return self._project(q_vec)[0]


def finetune_sentence_transformer(
    base_model: str,
    triples: Sequence[TrainingTriple],
    output_dir: str | Path,
    *,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
) -> SentenceTransformerEmbedder:
    """Fine-tune a Hugging Face SentenceTransformer with MultipleNegativesRankingLoss."""
    try:
        from sentence_transformers import InputExample, SentenceTransformer, losses
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for neural fine-tuning. "
            "Install with: pip install 'tamil-lit-rag[ml]'"
        ) from exc

    is_e5 = "e5" in base_model.lower()
    rows = triples_to_training_rows(triples, e5_prefixes=is_e5)
    if not rows:
        raise ValueError("Cannot fine-tune on an empty set of training triples.")

    model = SentenceTransformer(base_model)
    examples = [InputExample(texts=[r.query, r.positive, r.negative]) for r in rows]
    loader = DataLoader(examples, shuffle=True, batch_size=min(batch_size, len(examples)))
    train_loss = losses.MultipleNegativesRankingLoss(model=model)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model.fit(
        train_objectives=[(loader, train_loss)],
        epochs=epochs,
        warmup_steps=max(1, len(loader) // 5),
        optimizer_params={"lr": learning_rate},
        output_path=str(out_path),
        show_progress_bar=False,
    )
    return SentenceTransformerEmbedder(str(out_path))


def should_keep_finetuned(
    baseline: EvalSummary,
    finetuned: EvalSummary,
    *,
    min_mrr_gain: float = 1e-4,
) -> bool:
    """Wiki Principle #5 gate: keep the fine-tuned model only if metrics improve."""
    if finetuned.mrr - baseline.mrr >= min_mrr_gain:
        return True
    if abs(finetuned.mrr - baseline.mrr) < min_mrr_gain:
        # Tie-breaker: strictly better Recall@1 or Recall@3 without MRR regression
        for k in sorted(baseline.recall_at_k):
            if finetuned.recall_at_k.get(k, 0.0) - baseline.recall_at_k[k] >= min_mrr_gain:
                return True
    return False


def format_comparison_report(
    baseline_summaries: Sequence[EvalSummary],
    finetuned_summaries: Sequence[EvalSummary],
    *,
    base_label: str,
    finetuned_label: str,
    num_triples: int,
    corpus_size: int,
    loss_summary: str | None = None,
) -> str:
    """Generate a Markdown report comparing baseline vs. fine-tuned retrieval metrics."""
    base_map = {s.mode: s for s in baseline_summaries}
    ft_map = {s.mode: s for s in finetuned_summaries}
    ks = sorted(baseline_summaries[0].recall_at_k.keys())

    vec_keep = should_keep_finetuned(base_map["vector"], ft_map["vector"])
    hyb_keep = should_keep_finetuned(base_map["hybrid"], ft_map["hybrid"])
    decision = (
        "KEEP fine-tuned model (retrieval metrics improved)"
        if (vec_keep or hyb_keep)
        else "KEEP baseline (fine-tuning did not improve metrics on this eval set)"
    )

    lines = [
        "# Embedding Fine-Tuning vs. Baseline Report",
        "",
        f"- **Baseline embedder**: `{base_label}`",
        f"- **Fine-tuned embedder**: `{finetuned_label}`",
        f"- **Indexed verses**: {corpus_size}",
        f"- **Training triples**: {num_triples}",
        f"- **Evaluation questions**: {baseline_summaries[0].num_questions}",
    ]
    if loss_summary:
        lines.append(f"- **Training loss**: {loss_summary}")
    lines.extend(
        [
            f"- **Decision (Wiki Principle #5)**: **{decision}**",
            "",
            "| Mode | Metric | Baseline | Fine-Tuned | Delta |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )

    for mode in ("bm25", "vector", "hybrid"):
        if mode not in base_map or mode not in ft_map:
            continue
        b = base_map[mode]
        f = ft_map[mode]
        mrr_delta = f.mrr - b.mrr
        lines.append(
            f"| `{mode}` | MRR | {b.mrr:.4f} | {f.mrr:.4f} | {mrr_delta:+.4f} |"
        )
        for k in ks:
            b_val = b.recall_at_k[k]
            f_val = f.recall_at_k[k]
            lines.append(
                f"| `{mode}` | Recall@{k} | {b_val:.4f} | {f_val:.4f} | {f_val - b_val:+.4f} |"
            )

    lines.append("")
    return "\n".join(lines)


def _load_default_corpus() -> list[VerseRecord]:
    return (
        chunk_work_file("data/raw/aathichoodi_sample.txt", work_id="aathichoodi")
        + chunk_work_file("data/raw/thirukkural_sample.txt", work_id="thirukkural")
        + chunk_work_file("data/raw/naladiyar_sample.txt", work_id="naladiyar")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune an embedding model and compare Recall@K and MRR against baseline."
    )
    parser.add_argument(
        "--backend",
        choices=("torch-projection", "sentence-transformers"),
        default="torch-projection",
    )
    parser.add_argument("--base-model", default="intfloat/multilingual-e5-small")
    parser.add_argument("--dataset", default=None, help="Optional VerseRecord JSONL file.")
    parser.add_argument("--triples", default=None, help="Optional TrainingTriple JSONL file.")
    parser.add_argument("--questions", default="eval/questions.jsonl")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output-model", default="artifacts/finetuned_model")
    parser.add_argument("--output-report", default="eval/finetune_comparison_report.md")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5])
    args = parser.parse_args(argv)

    records = load_records_jsonl(args.dataset) if args.dataset else _load_default_corpus()
    triples = (
        load_triples_jsonl(args.triples)
        if args.triples
        else generate_triples(records, num_negatives=2)
    )
    questions = load_eval_questions(args.questions)

    loss_summary: str | None = None
    if args.backend == "sentence-transformers":
        base_embedder: Embedder = SentenceTransformerEmbedder(args.base_model)
        base_label = args.base_model
        ft_embedder: Embedder = finetune_sentence_transformer(
            args.base_model,
            triples,
            args.output_model,
            epochs=args.epochs,
        )
        ft_label = f"{args.base_model} (fine-tuned -> {args.output_model})"
    else:
        base_embedder = CharNgramEmbedder()
        base_label = "CharNgramEmbedder (offline baseline)"
        adapter = ContrastiveProjectionEmbedder(
            CharNgramEmbedder(),
            epochs=args.epochs,
        )
        corpus_texts = [
            "\n".join(p for p in (r.text, r.commentary, r.section) if p)
            for r in records
        ]
        losses = adapter.train_on_triples(corpus_texts, triples)
        loss_summary = f"{losses[0]:.4f} -> {losses[-1]:.4f} ({len(losses)} epochs)"
        ft_embedder = adapter
        ft_label = "ContrastiveProjectionEmbedder (PyTorch InfoNCE)"

    baseline_retriever = HybridRetriever(records, embedder=base_embedder)
    finetuned_retriever = HybridRetriever(records, embedder=ft_embedder)

    baseline_summaries = compare_modes(baseline_retriever, questions, ks=args.ks)
    finetuned_summaries = compare_modes(finetuned_retriever, questions, ks=args.ks)

    report = format_comparison_report(
        baseline_summaries,
        finetuned_summaries,
        base_label=base_label,
        finetuned_label=ft_label,
        num_triples=len(triples),
        corpus_size=len(records),
        loss_summary=loss_summary,
    )
    print(report)

    out_path = Path(args.output_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
