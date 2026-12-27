from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TF-IDF + LogReg baseline.")
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.parquet"))
    parser.add_argument("--test-path", type=Path, default=Path("data/processed/test.parquet"))
    parser.add_argument(
        "--out-path",
        type=Path,
        default=Path("reports/predictions/tfidf.parquet"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df = pd.read_parquet(args.train_path)
    test_df = pd.read_parquet(args.test_path)

    if "ticket_id" not in test_df.columns:
        test_df = test_df.reset_index().rename(columns={"index": "ticket_id"})

    clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=args.seed)),
        ]
    )
    clf.fit(train_df["text"].astype(str), train_df["root_cause"].astype(str))

    t0 = time.perf_counter()
    preds = clf.predict(test_df["text"].astype(str))
    probs = clf.predict_proba(test_df["text"].astype(str))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_row_ms = round(elapsed_ms / max(len(test_df), 1), 2)

    out_df = pd.DataFrame(
        {
            "ticket_id": test_df["ticket_id"].astype(str),
            "pred_root_cause": preds,
            "confidence": np.round(np.max(probs, axis=1), 4),
            "latency_ms": per_row_ms,
        }
    )
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out_path, index=False)
    print(f"Saved {len(out_df)} TF-IDF predictions to {args.out_path}")


if __name__ == "__main__":
    main()