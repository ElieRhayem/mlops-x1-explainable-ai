
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

TARGET = "y"
TEST_SIZE = 0.20
RANDOM_SEED = 42

EXPECTED_ROWS = 45_211
EXPECTED_FEATURES = 16


def main() -> None:
    print("Loading original dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Unexpected row count: {len(df)}")

    if TARGET not in df.columns:
        raise ValueError(f"Missing target column: {TARGET}")

    if len(df.columns) - 1 != EXPECTED_FEATURES:
        raise ValueError("Unexpected number of input features.")

    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values.")

    if not set(df[TARGET].unique()).issubset({"yes", "no"}):
        raise ValueError("Unexpected target labels.")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    print(f"Total records: {len(df)}")
    print(f"Training proportion: {1 - TEST_SIZE:.0%}")
    print(f"Testing proportion: {TEST_SIZE:.0%}")
    print(f"Random seed: {RANDOM_SEED}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    train_df = X_train.copy()
    train_df[TARGET] = y_train

    test_df = X_test.copy()
    test_df[TARGET] = y_test

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_path = OUTPUT_DIR / "train.csv"
    test_path = OUTPUT_DIR / "test.csv"
    manifest_path = OUTPUT_DIR / "split_manifest.json"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    manifest = {
        "dataset": "UCI Bank Marketing",
        "dataset_id": 222,
        "source_file": "bank-full.csv",
        "total_records": len(df),
        "input_features": EXPECTED_FEATURES,
        "target": TARGET,
        "test_size": TEST_SIZE,
        "random_seed": RANDOM_SEED,
        "stratified": True,
        "train_records": len(train_df),
        "test_records": len(test_df),
        "train_target_distribution": (
            train_df[TARGET].value_counts().to_dict()
        ),
        "test_target_distribution": (
            test_df[TARGET].value_counts().to_dict()
        ),
        "features": X.columns.tolist(),
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    assert len(train_df) + len(test_df) == len(df)

    assert set(train_df[TARGET].unique()) == {"yes", "no"}
    assert set(test_df[TARGET].unique()) == {"yes", "no"}

    assert list(train_df.columns) == list(test_df.columns)

    print("\nTRAINING DISTRIBUTION")
    print(train_df[TARGET].value_counts())
    print(
        train_df[TARGET]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nTESTING DISTRIBUTION")
    print(test_df[TARGET].value_counts())
    print(
        test_df[TARGET]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nSPLIT SUMMARY")
    print(f"Training records: {len(train_df)}")
    print(f"Testing records: {len(test_df)}")

    print("\nSaved:")
    print(train_path)
    print(test_path)
    print(manifest_path)

    print("\nDATA_SPLIT_SUCCESSFUL")


if __name__ == "__main__":
    main()
