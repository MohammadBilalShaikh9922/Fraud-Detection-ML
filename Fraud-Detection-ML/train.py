from pathlib import Path
import argparse
import json
import pandas as pd

from src.fraud_pipeline import load_dataset, train_and_save


def main():
    parser = argparse.ArgumentParser(description="Train credit-card fraud classifiers.")
    parser.add_argument("--data", default="data/raw/creditcard.csv",
                        help="Path to Kaggle creditcard.csv")
    parser.add_argument("--output", default="models", help="Model output directory")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--smote-strategy", type=float, default=0.5,
                        help="Desired minority/majority ratio after SMOTE; must be <= 1.")
    args = parser.parse_args()

    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be between 0 and 1.")
    if not 0 < args.smote_strategy <= 1:
        raise ValueError("--smote-strategy must be in (0, 1].")

    df = load_dataset(args.data)
    print(f"Loaded {len(df):,} rows and {len(df.columns):,} columns.")
    outcome = train_and_save(
        df, output_dir=args.output, test_size=args.test_size,
        smote_strategy=args.smote_strategy
    )
    print(f"\nBest model by Average Precision: {outcome['best_name']}")
    print(f"Saved artifacts to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
