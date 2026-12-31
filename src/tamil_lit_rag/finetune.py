"""Stretch goal (#9): Embedding model fine-tuning scaffold using SentenceTransformers.

Usage (requires optional ML dependencies in requirements-ml.txt):
    python -m tamil_lit_rag.finetune --triples data/processed/training_triples.jsonl --output models/tamil-lit-e5
"""

import argparse
from pathlib import Path
from typing import List

from .dataset_builder import load_jsonl


def finetune_embedding_model(
    triples_path: Path,
    output_dir: Path,
    base_model: str = "intfloat/multilingual-e5-small",
    epochs: int = 2,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
) -> None:
    """Fine-tune a multilingual embedding model with MultipleNegativesRankingLoss."""
    try:
        from sentence_transformers import InputExample, SentenceTransformer, losses
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise RuntimeError(
            "Fine-tuning requires optional ML dependencies. "
            "Install them with: pip install -r requirements-ml.txt"
        ) from exc

    rows = load_jsonl(triples_path)
    examples: List[InputExample] = []
    for row in rows:
        query = f"query: {row['query']}" if "e5" in base_model.lower() else row["query"]
        pos = f"passage: {row['positive_text']}" if "e5" in base_model.lower() else row["positive_text"]
        neg_texts = row.get("hard_negative_texts") or []
        if neg_texts:
            neg = f"passage: {neg_texts[0]}" if "e5" in base_model.lower() else neg_texts[0]
            examples.append(InputExample(texts=[query, pos, neg]))
        else:
            examples.append(InputExample(texts=[query, pos]))

    if not examples:
        raise ValueError(f"No training triples found in {triples_path}")

    model = SentenceTransformer(base_model)
    train_dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size)
    train_loss = losses.MultipleNegativesRankingLoss(model)

    warmup_steps = max(1, int(len(train_dataloader) * epochs * 0.1))
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": learning_rate},
        output_path=str(output_dir),
        show_progress_bar=True,
    )
    print(f"Saved fine-tuned model to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune embedding model on Tamil literature triples")
    parser.add_argument("--triples", type=Path, default=Path("data/processed/training_triples.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("models/tamil-lit-e5"))
    parser.add_argument("--base-model", type=str, default="intfloat/multilingual-e5-small")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    finetune_embedding_model(
        triples_path=args.triples,
        output_dir=args.output,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
