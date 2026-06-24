"""Training recipe for the math cross-encoder reranker (v2).

Fine-tunes a multilingual cross-encoder base model on (query, document) pairs
for mathematical information retrieval. Pointwise binary cross-entropy over
positive (judged relevant) and BM25-mined hard-negative pairs.

Canonical hyperparameters (single GPU, ~2 GPU-hours on a 16 GB card):
    base model      : Qwen/Qwen3-Reranker-0.6B (Apache 2.0)
    pairs           : 8580 train + 955 validation
    loss            : binary cross-entropy with logits (num_labels = 1)
    optimizer       : AdamW, learning rate 1e-5
    epochs          : 2
    batch size      : 4 (gradient accumulation 4 -> effective 16)
    max length      : 256 tokens
    warmup          : 10%
    precision       : fp16 (AMP)
    seed            : 42

Training data is a JSONL file with one object per line and fields
    query_text, doc_text, label   (label is 1 for relevant, 0 otherwise).

Usage:
    python scripts/train_reranker.py \
        --train data/math-rerank-train.jsonl \
        --val   data/math-rerank-val.jsonl \
        --base  Qwen/Qwen3-Reranker-0.6B \
        --out   models/math-cross-encoder-v2.0
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_pairs(path: Path):
    from sentence_transformers import InputExample

    samples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        samples.append(
            InputExample(
                texts=[rec["query_text"], rec["doc_text"]],
                label=float(rec["label"]),
            )
        )
    return samples


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--val", required=True, type=Path)
    p.add_argument("--base", default="Qwen/Qwen3-Reranker-0.6B")
    p.add_argument("--out", default="models/math-cross-encoder-v2.0", type=Path)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)

    from torch.utils.data import DataLoader
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder.evaluation import (
        CEBinaryClassificationEvaluator,
    )

    train_samples = load_pairs(args.train)
    val_samples = load_pairs(args.val)
    print(f"train pairs: {len(train_samples)}  val pairs: {len(val_samples)}")

    model = CrossEncoder(args.base, num_labels=1, max_length=args.max_length)

    train_loader = DataLoader(
        train_samples, shuffle=True, batch_size=args.batch_size
    )
    evaluator = CEBinaryClassificationEvaluator.from_input_examples(
        val_samples, name="val"
    )

    steps_per_epoch = math.ceil(len(train_loader) / 1)
    warmup_steps = int(steps_per_epoch * args.epochs * args.warmup_ratio)

    model.fit(
        train_dataloader=train_loader,
        evaluator=evaluator,
        epochs=args.epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": args.lr},
        use_amp=True,
        output_path=str(args.out),
        save_best_model=True,
    )

    model.save(str(args.out))
    print(f"saved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
