## Setup & Reproduction (VS Code / Windows PowerShell)

### 1. Environment & Dependencies

Open `D:\Github\capstone_project_LLMforIT` in VS Code and run the following in the integrated PowerShell terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks script activation, run:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

For the fine-tuned encoder on a CPU-only Windows machine, install the CPU wheel of PyTorch before running src/train_encoder.py:

```powershell
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
```

### 2. Configure API Key

Create a .env file in the repository root (ensure .env is listed in .gitignore) [or export it in the current PowerShell session]:

Code snippet
```
GEMINI_API_KEY=your_api_key_here
```

(Session-only alternative: $env:GEMINI_API_KEY = "your_api_key_here")


### 3. Run the End-to-End Pipeline

Run these commands sequentially from the repo root:

#### 1. Inspect and snapshot the Hugging Face dataset
```powershell
python src/inspect_data.py
```


#### 2. Normalize schema, deduplicate, and create stratified 70/15/15 splits
```powershell
python src/prepare_splits.py --raw-path data/raw/hf_snapshot.parquet --out-dir data/processed
```

#### 3. Baseline 0 — TF-IDF + Logistic Regression
```powershell
python src/train_tfidf.py
```

#### 4. Baseline 1 — Gemini API (smoke test first, then full zero-shot & few-shot)

```powershell
python src/run_api_baseline.py --mode zero-shot --limit 5
python src/run_api_baseline.py --mode zero-shot
python src/run_api_baseline.py --mode few-shot --shots-per-class 1
```


#### 5. Baseline 2 — Fine-tuned DistilBERT encoder
(Use --epochs 2 --batch-size 8 --max-length 192 on CPU-only machines)
```powershell
python src/train_encoder.py --epochs 3 --batch-size 16
```

#### 6. Consolidated evaluation & error-slice report

```powershell
python src/evaluate.py --test-path data/processed/test.parquet --preds-dir reports/predictions --out-dir reports
```




### 4. Expected Outputs

After all steps complete, verify these artifacts exist:

Stage,Expected Output Path(s),Contents
Data snapshot,data/raw/hf_snapshot.parquet,Raw copy of rjac/e-commerce-customer-support-qa
Processed splits,"data/processed/{train,val,test}.parquet","Deduplicated, stratified splits with ticket_id, root_cause, sentiment, is_ambiguous"
TF-IDF predictions,reports/predictions/tfidf.parquet,"Baseline predictions, confidence, latency"
Gemini API predictions,"reports/predictions/{zero_shot_api,few_shot_api}.jsonl","Structured predictions, schema_valid, rationale, latency_ms"
Encoder predictions,reports/predictions/fine_tuned_encoder.parquet,"Fine-tuned predictions, confidence, latency"
Evaluation summary,"reports/metrics_summary.csv, reports/metrics_detail.json","Macro-F1, Weighted-F1, accuracy, schema/enum validity, p50/p95 latency"
Visuals & error audit,"reports/confusion_matrices/*.png, reports/error_slices.csv",Per-model confusion matrices and top misclassified tickets




If you're setting up a fresh virtual environment in VS Code on Windows, [How to Create and Activate venv (Python Virtual Environment) in VS Code](https://www.youtube.com/watch?v=ZV8UgirnQzo) walks through creating and activating the `.venv` folder step by step.

<ElicitationsGroup message="Want to polish any remaining repo files before submitting?">
  <Elicitation label="Create a .gitignore for data, venv, and checkpoints" query="Write a .gitignore for D:\Github\capstone_project_LLMforIT covering .env, .venv, data/raw, checkpoints, and reports/confusion_matrices."/>
  <Elicitation label="Draft the final capstone results and error-analysis section" query="Write a concise capstone report template summarizing TF-IDF, Zero-Shot API, Few-Shot API, and Fine-Tuned Encoder results with error-slice discussion."/>
  <Elicitation label="Add a pytest smoke test for splits and schemas" query="Write a pytest smoke test checking zero ticket_id overlap across train/val/test splits and TicketAnalysis schema validation."/>
</ElicitationsGroup>
