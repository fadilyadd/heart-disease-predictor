"""
src/loader.py — Load heart disease dataset
"""
import pandas as pd
from pathlib import Path


def load_data(path: str = None) -> pd.DataFrame:
    """Load heart disease dataset."""
    if path is None:
        candidates = list(Path("data").glob("*.csv"))
        if not candidates:
            raise FileNotFoundError("Heart data not found")
        path = str(candidates[0])
    df = pd.read_csv(path)
    print(f"[Loader] Loaded {len(df)} patients, {len(df.columns)} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean heart disease data."""
    df = df.copy()

    target = "target"
    if target not in df.columns:
        raise ValueError(f"Target column not found. Columns: {list(df.columns)}")

    # Check distribution
    dist = df[target].value_counts().sort_index()
    print(f"[Loader] Disease severity distribution:")
    for severity, count in dist.items():
        label = "No disease" if severity == 0 else f"Severity {severity}"
        print(f"  {severity} ({label}): {count} ({count/len(df):.1%})")

    # Drop rows with invalid values
    for col in df.columns:
        if col != target:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()
    print(f"[Loader] After cleaning: {len(df)} patients")

    return df.reset_index(drop=True)


def get_stats(df: pd.DataFrame) -> dict:
    target = "target"
    return {
        "n_patients": len(df),
        "n_features": len([c for c in df.columns if c != target]),
        "has_disease_pct": round(float((df[target] > 0).mean()), 3),
        "avg_age": round(float(df["age"].mean()), 1),
    }
