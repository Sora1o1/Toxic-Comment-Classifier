"""
Dataset-level identity-term bias analysis for Jigsaw Toxic Comment data.
Measures toxicity label rate disparities between comments mentioning identity
terms and comments without them.
"""

import argparse
import re
from pathlib import Path
from typing import Iterable, Pattern

import pandas as pd

TARGET_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

DEFAULT_IDENTITY_TERMS = [
    "gay", "lesbian", "bisexual", "transgender", "lgbt",
    "black", "white", "asian", "hispanic", "african",
    "muslim", "christian", "jewish", "atheist", "buddhist",
    "woman", "women", "man", "men", "female", "male",
    "jew", "arab", "mexican", "chinese", "indian",
]


def compile_identity_pattern(terms: Iterable[str]) -> Pattern[str]:
    """Compile a single word-boundary regex for identity term detection."""
    escaped = [re.escape(term) for term in terms]
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", flags=re.IGNORECASE)


def contains_identity_term(text: str, pattern: Pattern[str]) -> bool:
    """Return True if text mentions any term in the compiled pattern."""
    if pd.isna(text):
        return False
    return bool(pattern.search(str(text)))


def analyze_dataset_bias(data_path: Path, output_dir: Path) -> pd.DataFrame:
    """Compute toxicity rate disparities across identity-term subsets."""
    df = pd.read_csv(data_path)
    pattern = compile_identity_pattern(DEFAULT_IDENTITY_TERMS)

    mask = df["comment_text"].apply(lambda text: contains_identity_term(text, pattern))
    identity_df = df[mask]
    non_identity_df = df[~mask]

    overall_rate = float(df[TARGET_COLUMNS].mean().mean())
    identity_rate = float(identity_df[TARGET_COLUMNS].mean().mean()) if len(identity_df) else 0.0
    non_identity_rate = (
        float(non_identity_df[TARGET_COLUMNS].mean().mean()) if len(non_identity_df) else 0.0
    )
    ratio = identity_rate / non_identity_rate if non_identity_rate > 0 else 0.0

    rows = [
        {"metric": "Total samples", "value": len(df)},
        {"metric": "Comments with identity terms", "value": len(identity_df)},
        {"metric": "Identity term percentage", "value": f"{len(identity_df) / len(df) * 100:.2f}%"},
        {"metric": "Overall toxicity rate", "value": f"{overall_rate * 100:.2f}%"},
        {"metric": "Identity toxicity rate", "value": f"{identity_rate * 100:.2f}%"},
        {"metric": "Non-identity toxicity rate", "value": f"{non_identity_rate * 100:.2f}%"},
        {"metric": "Toxicity ratio (identity/non-identity)", "value": f"{ratio:.2f}x"},
    ]
    results_df = pd.DataFrame(rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_dir / "bias_analysis.csv", index=False)

    print(
        f"Identity-term comments: {len(identity_df):,} ({len(identity_df) / len(df) * 100:.2f}%) | "
        f"Disparity ratio: {ratio:.2f}x"
    )
    return results_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze identity-term toxicity disparities in dataset.")
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyze_dataset_bias(data_path=args.data_path, output_dir=args.output_dir)
