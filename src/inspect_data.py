from datasets import load_dataset
from pathlib import Path

Path("data/raw").mkdir(parents=True, exist_ok=True)
ds = load_dataset("rjac/e-commerce-customer-support-qa")
split_name = "train" if "train" in ds else next(iter(ds.keys()))
df = ds[split_name].to_pandas()
df.to_parquet("data/raw/hf_snapshot.parquet", index=False)
print(df.shape, df.columns.tolist())
print(df.isna().sum())