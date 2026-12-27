from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ALLOWED_ROOT_CAUSES = {
    "shipping",
    "billing",
    "returns",
    "product",
    "account",
    "other",
}
ALLOWED_SENTIMENTS = {"positive", "neutral", "negative", "mixed"}

MODEL_SPECS = [
    ("tfidf", "TF-IDF + LogReg", False),
    ("zero_shot_api", "Zero-Shot API", True),
    ("few_shot_api", "Few-Shot API", True),
    ("fine_tuned_encoder", "Fine-Tuned Encoder", False),
]


def load_predictions(pred_dir: Path, model_key: str) -> pd.DataFrame | None:
    """Load predictions from parquet, jsonl, or csv if present."""
    for ext in (".parquet", ".jsonl", ".csv"):
        path = pred_dir / f"{model_key}{ext}"
        if not path.exists():
            continue
        if ext == ".parquet":
            return pd.read_parquet(path)
        if ext == ".jsonl":
            return pd.read_json(path, lines=True)
        return pd.read_csv(path)
    return None


def compute_schema_validity(df: pd.DataFrame, is_api: bool) -> dict[str, float]:
    """Compute Pydantic/JSON validity and taxonomy enum compliance rates."""
    n = len(df)
    if n == 0:
        return {"schema_validity_rate": np.nan, "enum_compliance_rate": np.nan}

    if "schema_valid" in df.columns:
        schema_rate = float(df["schema_valid"].fillna(False).astype(bool).mean())
    elif is_api and "raw_response" in df.columns:
        valid_count = 0
        for raw in df["raw_response"].fillna(""):
            try:
                parsed = json.loads(raw) if isinstance(raw, str) else raw
                if isinstance(parsed, dict) and "root_cause" in parsed:
                    valid_count += 1
            except Exception:
                pass
        schema_rate = valid_count / n
    else:
        schema_rate = 1.0

    preds = df["pred_root_cause"].fillna("").astype(str).str.strip().str.lower()
    enum_rate = float(preds.isin(ALLOWED_ROOT_CAUSES).mean())

    if "pred_sentiment" in df.columns:
        sent = df["pred_sentiment"].fillna("").astype(str).str.strip().str.lower()
        sent_rate = float(sent.isin(ALLOWED_SENTIMENTS).mean())
        enum_rate = 0.5 * (enum_rate + sent_rate)

    return {
        "schema_validity_rate": round(schema_rate, 4),
        "enum_compliance_rate": round(enum_rate, 4),
    }


def compute_latency_stats(df: pd.DataFrame) -> dict[str, float]:
    """Compute p50/p95 latency in milliseconds if latency_ms is present."""
    if "latency_ms" not in df.columns:
        return {"latency_p50_ms": np.nan, "latency_p95_ms": np.nan}
    vals = pd.to_numeric(df["latency_ms"], errors="coerce").dropna().to_numpy()
    if len(vals) == 0:
        return {"latency_p50_ms": np.nan, "latency_p95_ms": np.nan}
    return {
        "latency_p50_ms": round(float(np.percentile(vals, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(vals, 95)), 2),
    }


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: pd.Series,
    labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=30, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate capstone classifier runs.")
    parser.add_argument(
        "--test-path",
        type=Path,
        default=Path("data/processed/test.parquet"),
        help="Path to held-out test set (.parquet or .csv)",
    )
    parser.add_argument(
        "--preds-dir",
        type=Path,
        default=Path("reports/predictions"),
        help="Directory containing <model_key>.{parquet,jsonl,csv}",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports"),
        help="Directory for metrics_summary.csv, PNGs, and error_slices.csv",
    )
    parser.add_argument(
        "--top-errors",
        type=int,
        default=50,
        help="Max rows to keep in error_slices.csv",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cm_dir = args.out_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)

    if args.test_path.suffix == ".parquet":
        test_df = pd.read_parquet(args.test_path)
    else:
        test_df = pd.read_csv(args.test_path)

    if "ticket_id" not in test_df.columns:
        test_df = test_df.reset_index().rename(columns={"index": "ticket_id"})
    test_df["ticket_id"] = test_df["ticket_id"].astype(str)

    summary_rows: list[dict[str, Any]] = []
    detail_reports: dict[str, Any] = {}
    error_frames: list[pd.DataFrame] = []

    labels = sorted(ALLOWED_ROOT_CAUSES)

    for model_key, model_label, is_api in MODEL_SPECS:
        pred_df = load_predictions(args.preds_dir, model_key)
        if pred_df is None:
            print(f"[SKIP] No prediction file found for '{model_key}' in {args.preds_dir}")
            continue

        pred_df["ticket_id"] = pred_df["ticket_id"].astype(str)
        merged = test_df.merge(pred_df, on="ticket_id", how="left", suffixes=("", "_pred"))

        y_true = merged["root_cause"].fillna("other").astype(str).str.strip().str.lower()
        y_pred = (
            merged["pred_root_cause"]
            .fillna("__missing__")
            .astype(str)
            .str.strip()
            .str.lower()
        )

        macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        weighted_f1 = f1_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )
        acc = accuracy_score(y_true, y_pred)

        schema_stats = compute_schema_validity(merged, is_api=is_api)
        latency_stats = compute_latency_stats(merged)

        row: dict[str, Any] = {
            "model_key": model_key,
            "model": model_label,
            "n_rows": len(merged),
            "root_cause_macro_f1": round(float(macro_f1), 4),
            "root_cause_weighted_f1": round(float(weighted_f1), 4),
            "root_cause_acc": round(float(acc), 4),
            **schema_stats,
            **latency_stats,
        }

        if "sentiment" in merged.columns and "pred_sentiment" in merged.columns:
            s_true = merged["sentiment"].fillna("neutral").astype(str).str.strip().str.lower()
            s_pred = (
                merged["pred_sentiment"]
                .fillna("__missing__")
                .astype(str)
                .str.strip()
                .str.lower()
            )
            row["sentiment_macro_f1"] = round(
                float(f1_score(s_true, s_pred, average="macro", zero_division=0)), 4
            )
            row["sentiment_acc"] = round(float(accuracy_score(s_true, s_pred)), 4)

        summary_rows.append(row)

        detail_reports[model_key] = classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        )

        save_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            labels=labels,
            title=f"{model_label} — Root Cause",
            out_path=cm_dir / f"cm_{model_key}.png",
        )

        # Collect disagreements for error analysis
        mismatches = merged[y_true != y_pred].copy()
        if not mismatches.empty:
            mismatches["model_key"] = model_key
            mismatches["true_root_cause"] = y_true[y_true != y_pred]
            mismatches["pred_root_cause_norm"] = y_pred[y_true != y_pred]
            if "is_ambiguous" not in mismatches.columns:
                mismatches["is_ambiguous"] = False
            if "confidence" not in mismatches.columns:
                mismatches["confidence"] = np.nan
            keep_cols = [
                c
                for c in [
                    "model_key",
                    "ticket_id",
                    "true_root_cause",
                    "pred_root_cause_norm",
                    "is_ambiguous",
                    "confidence",
                    "rationale",
                    "text",
                ]
                if c in mismatches.columns
            ]
            error_frames.append(mismatches[keep_cols])

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows).sort_values(
            "root_cause_macro_f1", ascending=False
        )
        summary_path = args.out_dir / "metrics_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print("\n=== Metrics Summary ===")
        print(summary_df.to_string(index=False))

    detail_path = args.out_dir / "metrics_detail.json"
    detail_path.write_text(json.dumps(detail_reports, indent=2), encoding="utf-8")

    if error_frames:
        errors_df = pd.concat(error_frames, ignore_index=True)
        # Prioritize ambiguous tickets and high-confidence mistakes for review
        errors_df["_amb_rank"] = errors_df["is_ambiguous"].fillna(False).astype(int)
        errors_df["_conf_rank"] = pd.to_numeric(errors_df["confidence"], errors="coerce").fillna(0.5)
        errors_df = (
            errors_df.sort_values(["_amb_rank", "_conf_rank"], ascending=[False, False])
            .drop(columns=["_amb_rank", "_conf_rank"])
            .head(args.top_errors)
        )
        errors_path = args.out_dir / "error_slices.csv"
        errors_df.to_csv(errors_path, index=False)
        print(f"\nSaved {len(errors_df)} error rows to {errors_path}")


if __name__ == "__main__":
    main()