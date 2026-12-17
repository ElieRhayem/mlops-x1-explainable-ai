
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"
FIGURES_DIR = PROJECT_ROOT / "artifacts" / "figures"
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"

EXPECTED_ROWS = 45_211
EXPECTED_FEATURES = 16
TARGET = "y"


def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows, found {len(df)}."
        )

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    if len(df.columns) != EXPECTED_FEATURES + 1:
        raise ValueError(
            f"Expected 16 input features and 1 target. "
            f"Found {len(df.columns) - 1} input features."
        )

    return df


def analyze_data(df: pd.DataFrame) -> str:
    numerical = df.select_dtypes(include="number").columns.tolist()
    categorical = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    report = []

    def add(title: str, content: str = "") -> None:
        report.append(f"\n{'=' * 65}\n{title}\n{'=' * 65}\n{content}")

    add(
        "DATASET OVERVIEW",
        f"Rows: {len(df)}\n"
        f"Columns including target: {len(df.columns)}\n"
        f"Input features: {len(df.columns) - 1}\n"
        f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB",
    )

    add("COLUMN NAMES", "\n".join(df.columns.tolist()))

    add("DATA TYPES", df.dtypes.to_string())

    add(
        "NUMERICAL FEATURES",
        "\n".join(numerical),
    )

    add(
        "CATEGORICAL FEATURES",
        "\n".join(categorical),
    )

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    add(
        "MISSING VALUES",
        missing.to_string() if not missing.empty
        else "No actual missing values found.",
    )

    add(
        "DUPLICATE RECORDS",
        f"Duplicate rows: {df.duplicated().sum()}",
    )

    add(
        "TARGET DISTRIBUTION",
        df[TARGET].value_counts(dropna=False).to_string()
        + "\n\nPercentages:\n"
        + df[TARGET].value_counts(normalize=True).mul(100).round(2).to_string(),
    )

    add(
        "NUMERICAL FEATURE STATISTICS",
        df[numerical].describe().round(2).to_string(),
    )

    add(
        "UNKNOWN VALUES IN CATEGORICAL FEATURES",
        df[categorical].apply(
            lambda column: (column == "unknown").sum()
        ).to_string(),
    )

    add(
        "DURATION BY TARGET",
        df.groupby(TARGET)["duration"].agg(
            ["count", "mean", "median", "std", "min", "max"]
        ).round(2).to_string(),
    )

    add(
        "DURATION CORRELATION WITH NUMERICAL FEATURES",
        df[numerical].corr()["duration"].sort_values(
            ascending=False
        ).round(3).to_string(),
    )

    add(
        "FIRST FIVE RECORDS",
        df.head().to_string(index=False),
    )

    return "\n".join(report)


def generate_plots(df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Target distribution
    target_counts = df[TARGET].value_counts()

    fig, ax = plt.subplots(figsize=(7, 5))
    target_counts.plot(
        kind="bar",
        ax=ax,
        rot=0,
    )
    ax.set_title("Bank Marketing Target Distribution")
    ax.set_xlabel("Subscription")
    ax.set_ylabel("Number of customers")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Numerical feature distributions
    numerical = df.select_dtypes(include="number").columns.tolist()

    df[numerical].hist(
        figsize=(16, 12),
        bins=30,
        edgecolor="black",
    )

    plt.suptitle("Numerical Feature Distributions", fontsize=16)
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "numerical_distributions.png",
        dpi=150,
    )
    plt.close("all")

    # 3. Duration distribution
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        df["duration"],
        bins=50,
        edgecolor="black",
    )

    ax.set_title("Distribution of Call Duration")
    ax.set_xlabel("Duration (seconds)")
    ax.set_ylabel("Number of customers")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "duration_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Duration grouped by subscription
    fig, ax = plt.subplots(figsize=(8, 5))

    groups = [
        df.loc[df[TARGET] == label, "duration"]
        for label in ["no", "yes"]
    ]

    ax.boxplot(
        groups,
        tick_labels=["No subscription", "Subscription"],
        showfliers=False,
    )

    ax.set_title("Call Duration by Subscription Outcome")
    ax.set_ylabel("Duration (seconds)")

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "duration_by_target.png",
        dpi=150,
    )
    plt.close(fig)

    # 5. Numerical correlation heatmap
    correlation = df[numerical].corr()

    fig, ax = plt.subplots(figsize=(11, 8))

    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(numerical)))
    ax.set_yticks(range(len(numerical)))
    ax.set_xticklabels(numerical, rotation=45, ha="right")
    ax.set_yticklabels(numerical)

    ax.set_title("Numerical Feature Correlation Matrix")
    fig.colorbar(image, ax=ax, label="Correlation")

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "correlation_matrix.png",
        dpi=150,
    )
    plt.close(fig)

    print(f"Figures saved in: {FIGURES_DIR}")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Bank Marketing dataset...")
    df = load_data()

    print("Analyzing dataset...")
    report = analyze_data(df)

    report_file = REPORTS_DIR / "eda_summary.txt"
    report_file.write_text(report, encoding="utf-8")

    print("\n" + report)

    print("\nGenerating visualizations...")
    generate_plots(df)

    print("\nEDA_COMPLETED_SUCCESSFULLY")
    print(f"Report saved to: {report_file}")


if __name__ == "__main__":
    main()
