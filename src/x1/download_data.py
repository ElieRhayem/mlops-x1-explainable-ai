
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_FILE = RAW_DATA_DIR / "bank-full.csv"


def main() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading UCI Bank Marketing dataset...")
    dataset = fetch_ucirepo(id=222)

    features = dataset.data.features
    targets = dataset.data.targets

    if features is None or targets is None:
        raise RuntimeError("UCI dataset did not return features and targets.")

    if len(features) != len(targets):
        raise ValueError("Features and targets have different row counts.")

    if "y" not in targets.columns:
        raise ValueError(
            f"Expected target column 'y'. Found: {list(targets.columns)}"
        )

    data = pd.concat(
        [
            features.reset_index(drop=True),
            targets.reset_index(drop=True),
        ],
        axis=1,
    )

    if len(data) != 45_211:
        raise ValueError(
            f"Unexpected dataset size: {len(data)} records. "
            "Expected 45,211."
        )

    if len(features.columns) != 16:
        raise ValueError(
            f"Unexpected number of input features: {len(features.columns)}."
        )

    if data["y"].isna().any():
        raise ValueError("Target column contains missing values.")

    data.to_csv(OUTPUT_FILE, index=False)

    print("\nDATASET_DOWNLOAD_SUCCESSFUL")
    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Records: {len(data):,}")
    print(f"Input features: {len(features.columns)}")
    print("Target: y")
    print(f"File size: {OUTPUT_FILE.stat().st_size / 1024:.2f} KB")


if __name__ == "__main__":
    main()
