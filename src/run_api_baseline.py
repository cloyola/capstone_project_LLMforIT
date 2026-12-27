from __future__ import annotations

import argparse
import json
import os
from dotenv import load_dotenv
load_dotenv()
import time
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from google import genai
from pydantic import BaseModel, Field, ValidationError

RootCause = Literal["shipping","billing","returns","product","account","other",]
Sentiment = Literal["positive", "neutral", "negative", "mixed"]

DEFAULT_MODEL = "gemini-3.5-flash-lite"  # fast, cost-effective default

SYSTEM_INSTRUCTION = """You are an e-commerce customer support triage analyst.
Classify each ticket strictly into one allowed root_cause and one allowed sentiment.
Disambiguation rules:
- shipping: delivery delays, tracking, couriers, transit, missing parcels.
- billing: charges, invoices, payment declines, taxes, promo codes, checkout errors.
- returns: refunds, exchanges, RMA requests, cancellations.
- product: defects, damage, sizing/fit, catalog inaccuracies, quality complaints.
- account: login, 2FA, password resets, email/profile updates, security.
- other: general inquiries or issues that do not fit the categories above.
Keep rationale concise and grounded in the ticket text."""

class TicketAnalysis(BaseModel):
    root_cause: RootCause
    sentiment: Sentiment
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(max_length=240)

def load_few_shot_examples(train_path: Path, shots_per_class: int = 1, seed: int = 42) -> list[dict[str, str]]:
    """Sample balanced few-shot examples strictly from train.parquet (no test leakage)."""
    if not train_path.exists():
        return []
    df = pd.read_parquet(train_path)
    required = {"text", "root_cause", "sentiment"}
    if not required.issubset(df.columns):
        return []

    sampled: list[dict[str, str]] = []
    for label, grp in df.groupby("root_cause"):
        if label not in {"shipping", "billing", "returns", "product", "account", "other"}:
            continue
        take = grp.sample(n=min(shots_per_class, len(grp)), random_state=seed)
        for _, row in take.iterrows():
            snippet = str(row["text"]).strip()
            if len(snippet) > 600:
                snippet = snippet[:600] + "..."
            sampled.append(
                {
                    "text": snippet,
                    "root_cause": str(row["root_cause"]),
                    "sentiment": str(row["sentiment"]),
                }
            )
    return sampled


def build_prompt(ticket_text: str, mode: str, examples: list[dict[str, str]]) -> str:
    clipped = ticket_text.strip()
    if len(clipped) > 4000:
        clipped = clipped[:4000] + "\n...[truncated]"

    sections: list[str] = []
    if mode == "few-shot" and examples:
        ex_blocks = []
        for i, ex in enumerate(examples, start=1):
            ex_blocks.append(
                f"Example {i}:\n"
                f"Ticket: {ex['text']}\n"
                f"Output: {{\"root_cause\": \"{ex['root_cause']}\", \"sentiment\": \"{ex['sentiment']}\", "
                f"\"confidence\": 0.9, \"rationale\": \"Matches {ex['root_cause']} support pattern.\"}}"
            )
        sections.append("Reference examples (do not copy literally):\n" + "\n\n".join(ex_blocks))

    sections.append(f"Classify this support ticket:\n{clipped}")
    return "\n\n".join(sections)


def load_completed_ids(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    done: set[str] = set()
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "ticket_id" in rec:
                    done.add(str(rec["ticket_id"]))
            except json.JSONDecodeError:
                continue
    return done


def call_gemini_structured(
    client: genai.Client,
    model: str,
    prompt: str,
    max_retries: int = 3,
    base_backoff_s: float = 1.5,
) -> tuple[TicketAnalysis | None, str, float, bool, str | None]:
    """Invoke Gemini structured output with retries; returns (parsed, raw_text, latency_ms, valid, error)."""
    schema = TicketAnalysis.model_json_schema()
    last_err: str | None = None
    last_raw = ""

    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            response = client.interactions.create(
                model=model,
                system_instruction=SYSTEM_INSTRUCTION,
                input=prompt,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema,
                },
                generation_config={
                    "temperature": 0.0,
                    "max_output_tokens": 512,
                },
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            raw_text = (getattr(response, "output_text", None) or "").strip()
            last_raw = raw_text

            parsed = TicketAnalysis.model_validate_json(raw_text)
            return parsed, raw_text, round(latency_ms, 2), True, None
        except ValidationError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            last_err = f"ValidationError: {exc.errors(include_url=False)[:2]}"
            return None, last_raw, round(latency_ms, 2), False, last_err
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(base_backoff_s * (2**attempt))
            else:
                return None, last_raw, round(latency_ms, 2), False, last_err

    return None, last_raw, 0.0, False, last_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-shot or few-shot Gemini baseline.")
    parser.add_argument(
        "--test-path",
        type=Path,
        default=Path("data/processed/test.parquet"),
        help="Input test split (.parquet or .csv)",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=Path("data/processed/train.parquet"),
        help="Train split used only for few-shot examples",
    )
    parser.add_argument(
        "--mode",
        choices=["zero-shot", "few-shot"],
        default="zero-shot",
        help="Prompting mode",
    )
    parser.add_argument(
        "--shots-per-class",
        type=int,
        default=1,
        help="Examples per root_cause class in few-shot mode",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        help="Gemini model ID",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/predictions"),
        help="Output directory for JSONL predictions",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional row cap for smoke testing (0 = all rows)",
    )
    parser.add_argument(
        "--sleep-s",
        type=float,
        default=0.0,
        help="Optional delay between requests to respect rate limits",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for few-shot sampling",
    )
    args = parser.parse_args()

    if not os.getenv("GEMINI_API_KEY"):
        raise EnvironmentError("GEMINI_API_KEY is not set. Export it or load .env in VS Code.")

    df = (
        pd.read_parquet(args.test_path)
        if args.test_path.suffix == ".parquet"
        else pd.read_csv(args.test_path)
    )
    if "ticket_id" not in df.columns:
        df = df.reset_index().rename(columns={"index": "ticket_id"})
    df["ticket_id"] = df["ticket_id"].astype(str)

    if args.limit > 0:
        df = df.head(args.limit).copy()

    model_key = "zero_shot_api" if args.mode == "zero-shot" else "few_shot_api"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{model_key}.jsonl"

    done_ids = load_completed_ids(out_path)
    examples = (
        load_few_shot_examples(args.train_path, shots_per_class=args.shots_per_class, seed=args.seed)
        if args.mode == "few-shot"
        else []
    )

    client = genai.Client()
    total = len(df)
    valid_count = 0
    processed_count = 0

    with out_path.open("a", encoding="utf-8") as out_f:
        for idx, row in df.iterrows():
            ticket_id = str(row["ticket_id"])
            if ticket_id in done_ids:
                continue

            prompt = build_prompt(str(row["text"]), mode=args.mode, examples=examples)
            parsed, raw_text, latency_ms, valid, err = call_gemini_structured(
                client=client,
                model=args.model,
                prompt=prompt,
            )

            record: dict[str, Any] = {
                "ticket_id": ticket_id,
                "model_key": model_key,
                "model_name": args.model,
                "mode": args.mode,
                "pred_root_cause": parsed.root_cause if parsed else None,
                "pred_sentiment": parsed.sentiment if parsed else None,
                "confidence": parsed.confidence if parsed else None,
                "rationale": parsed.rationale if parsed else None,
                "schema_valid": valid,
                "latency_ms": latency_ms,
                "error": err,
                "raw_response": raw_text if not valid else None,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

            processed_count += 1
            if valid:
                valid_count += 1

            if processed_count % 25 == 0 or (idx + 1) == total:
                print(
                    f"[{model_key}] progress={idx + 1}/{total} "
                    f"new_valid={valid_count}/{max(processed_count, 1)} last_ms={latency_ms}"
                )

            if args.sleep_s > 0:
                time.sleep(args.sleep_s)

    print(f"Done. Wrote predictions to {out_path}")


if __name__ == "__main__":
    main()