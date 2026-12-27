from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

LABEL_LIST = ["account", "billing", "other", "product", "returns", "shipping"]
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}


def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if "ticket_id" not in df.columns:
        df = df.reset_index().rename(columns={"index": "ticket_id"})
    df["ticket_id"] = df["ticket_id"].astype(str)
    df["label"] = (
        df["root_cause"]
        .fillna("other")
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda x: LABEL2ID.get(x, LABEL2ID["other"]))
    )
    return df


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune encoder for root_cause.")
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.parquet"))
    parser.add_argument("--val-path", type=Path, default=Path("data/processed/val.parquet"))
    parser.add_argument("--test-path", type=Path, default=Path("data/processed/test.parquet"))
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/distilbert_root_cause"))
    parser.add_argument(
        "--preds-out",
        type=Path,
        default=Path("reports/predictions/fine_tuned_encoder.parquet"),
    )
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df = load_split(args.train_path)
    val_df = load_split(args.val_path)
    test_df = load_split(args.test_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize_batch(batch: dict) -> dict:
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    train_ds = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False).map(
        tokenize_batch, batched=True
    )
    val_ds = Dataset.from_pandas(val_df[["text", "label"]], preserve_index=False).map(
        tokenize_batch, batched=True
    )
    test_ds = Dataset.from_pandas(test_df[["text", "label"]], preserve_index=False).map(
        tokenize_batch, batched=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    use_fp16 = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=str(args.out_dir),
        eval_strategy="epoch",  # current Transformers arg name
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        fp16=use_fp16,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,  # current Transformers arg name
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    t0 = time.perf_counter()
    pred_output = trainer.predict(test_ds)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_row_ms = round(elapsed_ms / max(len(test_df), 1), 2)

    logits = pred_output.predictions
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    pred_ids = np.argmax(probs, axis=-1)
    confidences = np.max(probs, axis=-1)

    preds_df = pd.DataFrame(
        {
            "ticket_id": test_df["ticket_id"].values,
            "pred_root_cause": [ID2LABEL[int(i)] for i in pred_ids],
            "confidence": np.round(confidences, 4),
            "latency_ms": per_row_ms,
        }
    )

    args.preds_out.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_parquet(args.preds_out, index=False)
    print(f"Saved {len(preds_df)} encoder predictions to {args.preds_out}")


if __name__ == "__main__":
    main()