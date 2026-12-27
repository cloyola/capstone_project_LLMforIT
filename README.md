# Customer Support Root-Cause Classification

This capstone project compares approaches for automatically triaging e-commerce support tickets. Given ticket text, each model predicts a **root-cause category** and, where supported, a **sentiment**.

The goal is not only to produce predictions, but to practice the full machine-learning workflow:

1. Prepare and inspect real support data.
2. Create reproducible train, validation, and test sets.
3. Build baseline and fine-tuned classifiers.
4. Evaluate accuracy, speed, and structured-output quality.
5. Inspect mistakes to identify ambiguous or difficult cases.

## Learning Objectives

By following this project, you will learn how to:

- normalize inconsistent text labels into a fixed taxonomy;
- prevent duplicate tickets and evaluate each model on unseen data;
- compare prompting strategies with a fine-tuned neural encoder;
- measure both classification quality and API/latency behavior; and
- use confusion matrices and error slices to understand model failures.

## Project Taxonomy

The allowed `root_cause` labels are:

| Label | Example ticket issue |
|---|---|
| `shipping` | Delivery delays, tracking, courier problems, or missing parcels |
| `billing` | Charges, invoices, failed payments, taxes, or promo codes |
| `returns` | Refunds, exchanges, cancellations, or RMA requests |
| `product` | Defects, damage, sizing, catalog errors, or quality complaints |
| `account` | Login, password reset, profile, authentication, or security |
| `other` | A valid ticket that does not fit the categories above |

Allowed sentiments are `positive`, `neutral`, `negative`, and `mixed`.

## Repository Workflow

```text
raw dataset
    |
    v
inspect_data.py --> data/raw/hf_snapshot.parquet
    |
    v
prepare_splits.py --> train / validation / test Parquet files
    |
    +--> run_api_baseline.py --> zero-shot and few-shot API predictions
    |
    +--> train_encoder.py --> fine-tuned DistilBERT predictions
    |
    v
evaluate.py --> metrics, confusion matrices, and error analysis
```

## Windows and VS Code Setup

Open this repository in VS Code and use **Terminal > New Terminal**. The commands below assume PowerShell is open at the repository root.

### 1. Create an isolated Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, permit local virtual-environment scripts for the current Windows user:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

If you plan to train the encoder on a CPU-only machine, install the CPU build of PyTorch:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2. Configure the Gemini API

Create a `.env` file in the repository root:

```dotenv
GEMINI_API_KEY=your_api_key_here
```

For the current PowerShell session only, use:

```powershell
$env:GEMINI_API_KEY = "your_api_key_here"
```

Do not commit the API key. The repository `.gitignore` already excludes `.env`.

## Run the Pipeline

### 1. Download and snapshot the source dataset

This step downloads `rjac/e-commerce-customer-support-qa` and saves a local raw snapshot.

```powershell
python src/inspect_data.py
```

### 2. Clean and split the data

The preparation script:

- finds the available text and label columns;
- joins related text fields;
- creates a stable ticket ID;
- removes duplicate tickets;
- normalizes root-cause and sentiment values;
- marks likely ambiguous rows; and
- creates stratified 70% / 15% / 15% train, validation, and test splits.

```powershell
python src/prepare_splits.py --raw-path data/raw/hf_snapshot.parquet --out-dir data/processed
```

The random seed is `42` by default. To preserve reproducibility, use the same seed in later steps.

### 3. Run Gemini baselines

First run a small smoke test:

```powershell
python src/run_api_baseline.py --mode zero-shot --limit 5
```

Then run the complete zero-shot baseline:

```powershell
python src/run_api_baseline.py --mode zero-shot
```

Finally, run the few-shot baseline with one training example per root-cause class:

```powershell
python src/run_api_baseline.py --mode few-shot --shots-per-class 1
```

Few-shot examples are sampled only from `train.parquet`, so test tickets are not used to construct prompts.

### 4. Train the local encoder

The encoder is `distilbert-base-uncased`, fine-tuned to predict `root_cause`.

For a CPU-only machine, use a smaller configuration to reduce memory use:

```powershell
python src/train_encoder.py --epochs 2 --batch-size 8 --max-length 192
```

For a GPU-equipped machine, the default configuration can be used:

```powershell
python src/train_encoder.py --epochs 3 --batch-size 16
```

Training outputs and model checkpoints are written to `checkpoints/distilbert_root_cause/`.

### 5. Compare all available models

```powershell
python src/evaluate.py --test-path data/processed/test.parquet --preds-dir reports/predictions --out-dir reports
```

The evaluator loads prediction files automatically. Prediction files that have not been generated are skipped and reported in the terminal.

## Generated Files

| Stage | Output | Purpose |
|---|---|---|
| Dataset snapshot | `data/raw/hf_snapshot.parquet` | Local copy of the Hugging Face dataset |
| Prepared data | `data/processed/train.parquet` | Training examples |
| Prepared data | `data/processed/val.parquet` | Validation examples for model selection |
| Prepared data | `data/processed/test.parquet` | Held-out examples for final evaluation |
| Gemini predictions | `reports/predictions/zero_shot_api.jsonl` | Zero-shot API predictions |
| Gemini predictions | `reports/predictions/few_shot_api.jsonl` | Few-shot API predictions |
| Encoder predictions | `reports/predictions/fine_tuned_encoder.parquet` | Fine-tuned encoder predictions |
| Evaluation summary | `reports/metrics_summary.csv` | Comparison of model metrics |
| Detailed evaluation | `reports/metrics_detail.json` | Per-class precision, recall, and F1 |
| Confusion matrices | `reports/confusion_matrices/*.png` | Visual comparison of prediction mistakes |
| Error analysis | `reports/error_slices.csv` | Ambiguous or high-confidence misclassified tickets |

## Understanding the Metrics

- **Accuracy** measures the fraction of tickets classified correctly.
- **Macro-F1** gives every root-cause class equal weight.
- **Weighted-F1** weights each class by the number of true tickets.
- **Schema validity** indicates whether an API result followed the required Pydantic/JSON structure.
- **Enum compliance** indicates whether predicted values belong to the allowed labels.
- **Latency p50/p95** summarize typical and slower response times; p95 means 95% of measured requests completed within that time.

Macro-F1 is especially useful here because support categories may contain different numbers of examples.

## Current Baseline Status

The repository includes two Gemini baselines and a fine-tuned DistilBERT baseline. A TF-IDF implementation is referenced by the evaluator, but no `src/train_tfidf.py` script is currently present, so evaluation skips TF-IDF unless that prediction file is added.
