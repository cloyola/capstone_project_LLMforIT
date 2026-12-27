from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ALLOWED_ROOT_CAUSES = {
    "shipping",
    "billing",
    "returns",
    "product",
    "account",
    "other",
}
ALLOWED_SENTIMENTS = {"positive", "neutral", "negative", "mixed"}

ROOT_CAUSE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("shipping", ("ship", "deliver", "track", "courier", "transit", "delay", "dispatch")),
    ("billing", ("bill", "pay", "charge", "invoice", "card", "checkout", "price", "tax", "coupon")),
    ("returns", ("return", "refund", "exchange", "cancel", "rma")),
    ("product", ("product", "item", "defect", "damage", "broken", "size", "sizing", "catalog", "quality")),
    ("account", ("account", "login", "password", "auth", "profile", "security", "verify", "email")),
]

SENTIMENT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("mixed", ("mix", "both", "conflict", "ambig")),
    ("negative", ("neg", "ang", "frustrat", "upset", "bad", "poor", "complaint")),
    ("positive", ("pos", "hap", "satis", "good", "great", "love")),
    ("neutral", ("neu", "info", "inquiry", "question")),
]


def _pick_column(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(f"Could not find any of {candidates} in columns: {list(df.columns)}")
    return None


def _normalize_root_cause(raw_val: object) -> str:
    val = str(raw_val or "").strip().lower()
    if val in ALLOWED_ROOT_CAUSES:
        return val
    cleaned = re.sub(r"[^a-z0-9]+", " ", val)
    for target, keywords in ROOT_CAUSE_RULES:
        if any(kw in cleaned for kw in keywords):
            return target
    return "other"


def _normalize_sentiment(raw_val: object) -> str:
    val = str(raw_val or "").strip().lower()
    if val in ALLOWED_SENTIMENTS:
        return val
    cleaned = re.sub(r"[^a-z0-9]+", " ", val)
    for target, keywords in SENTIMENT_RULES:
        if any(kw in cleaned for kw in keywords):
            return target
    return "neutral"


def _extract_text(row: pd.Series, text_cols: list[str]) -> str:
    parts: list[str] = []
    for col in text_cols:
        val = row.get(col)
        if isinstance(val, dict):
            val = " ".join(f"{k}: {v}" for k, v in val.items() if v)
        if val is not None and not pd.isna(val):
            s = str(val).strip()
            if s:
                parts.append(s)
    # Prefer full transcript/conversation if available; otherwise join non-empty text fields.
    return "\n\n".join(dict.fromkeys(parts))


def generate_processed_splits(
    raw_df: pd.DataFrame,
    out_dir: Path = Path("data/processed"),
    val_size: float = 0.15,
    test_size: float = 0.15,
    min_class_count: int = 3,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Normalize raw support data, deduplicate, flag ambiguity, and save stratified splits."""
    if val_size + test_size >= 1.0 or val_size <= 0 or test_size <= 0:
        raise ValueError("val_size and test_size must be positive and sum to less than 1.0.")

    df = raw_df.copy()

    text_candidates = ["conversation", "qa", "text", "query", "ticket_text", "message", "instruction"]
    present_text_cols = [c for c in text_candidates if c in {col.lower() for col in df.columns}]
    if not present_text_cols:
        raise KeyError(f"No text column found in {list(df.columns)}")
    col_lookup = {c.lower(): c for c in df.columns}
    actual_text_cols = [col_lookup[c] for c in present_text_cols]

    root_col = _pick_column(df, ["issue_area", "root_cause", "category", "topic"])
    sent_col = _pick_column(df, ["customer_sentiment", "sentiment"], required=False)
    comp_col = _pick_column(df, ["issue_complexity", "complexity"], required=False)
    sub_col = _pick_column(df, ["issue_category", "issue_sub_category"], required=False)

    processed = pd.DataFrame()
    processed["text"] = df.apply(lambda r: _extract_text(r, actual_text_cols), axis=1)
    processed = processed[processed["text"].str.len() > 0].copy()

    processed["ticket_id"] = processed["text"].apply(
        lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]
    )
    processed = processed.drop_duplicates(subset=["ticket_id"]).reset_index(drop=True)

    raw_indices = processed.index
    processed["raw_issue_area"] = df.loc[raw_indices, root_col].astype(str) if root_col else "other"
    processed["root_cause"] = processed["raw_issue_area"].apply(_normalize_root_cause)

    if sent_col:
        processed["sentiment"] = df.loc[raw_indices, sent_col].apply(_normalize_sentiment)
    else:
        processed["sentiment"] = "neutral"

    if comp_col:
        processed["complexity"] = df.loc[raw_indices, comp_col].fillna("unknown").astype(str)
    else:
        processed["complexity"] = "unknown"

    if sub_col:
        processed["raw_sub_category"] = df.loc[raw_indices, sub_col].fillna("").astype(str)

    # Merge ultra-rare classes into 'other' so stratification is reliable.
    counts = processed["root_cause"].value_counts()
    rare_classes = set(counts[counts < min_class_count].index)
    if rare_classes:
        processed["root_cause"] = processed["root_cause"].where(
            ~processed["root_cause"].isin(rare_classes), "other"
        )

    # Flag likely ambiguous rows for slice evaluation in evaluate.py.
    word_counts = processed["text"].str.split().str.len()
    processed["is_ambiguous"] = (processed["sentiment"] == "mixed") | (
        word_counts >= word_counts.quantile(0.90)
    )

    # Stratified train / temp (val + test) split, falling back if a stratum is too small.
    temp_size = val_size + test_size
    stratify_all = processed["root_cause"] if processed["root_cause"].value_counts().min() >= 2 else None

    train_df, temp_df = train_test_split(
        processed,
        test_size=temp_size,
        random_state=random_state,
        stratify=stratify_all,
    )

    val_ratio_in_temp = val_size / temp_size
    stratify_temp = (
        temp_df["root_cause"] if temp_df["root_cause"].value_counts().min() >= 2 else None
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=1.0 - val_ratio_in_temp,
        random_state=random_state,
        stratify=stratify_temp,
    )

    splits = {
        "train": train_df.assign(split="train").reset_index(drop=True),
        "val": val_df.assign(split="val").reset_index(drop=True),
        "test": test_df.assign(split="test").reset_index(drop=True),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split_df in splits.items():
        split_df.to_parquet(out_dir / f"{name}.parquet", index=False)

    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate processed train/val/test splits.")
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=Path("data/raw/hf_snapshot.parquet"),
        help="Path to raw snapshot (.parquet or .csv)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for train.parquet, val.parquet, test.parquet",
    )
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--min-class-count", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_df = (
        pd.read_parquet(args.raw_path)
        if args.raw_path.suffix == ".parquet"
        else pd.read_csv(args.raw_path)
    )
    splits = generate_processed_splits(
        raw_df=raw_df,
        out_dir=args.out_dir,
        val_size=args.val_size,
        test_size=args.test_size,
        min_class_count=args.min_class_count,
        random_state=args.seed,
    )
    for name, df in splits.items():
        print(f"{name}: {len(df)} rows | root_cause={df['root_cause'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()