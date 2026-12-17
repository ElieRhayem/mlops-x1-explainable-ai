
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TARGET = "y"
LEAKAGE_FEATURE = "duration"

NUMERICAL_FEATURES = [
    "age",
    "balance",
    "day_of_week",
    "duration",
    "campaign",
    "pdays",
    "previous",
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]


def load_splits() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Train/test files not found. Run split_data.py first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET].map({"no": 0, "yes": 1})

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].map({"no": 0, "yes": 1})

    if y_train.isna().any() or y_test.isna().any():
        raise ValueError("Unexpected target labels.")

    return X_train, y_train, X_test, y_test


def get_feature_columns(
    X: pd.DataFrame,
    include_duration: bool = True,
) -> tuple[list[str], list[str]]:
    numerical = [
        feature
        for feature in NUMERICAL_FEATURES
        if feature in X.columns
    ]

    categorical = [
        feature
        for feature in CATEGORICAL_FEATURES
        if feature in X.columns
    ]

    if not include_duration:
        numerical = [
            feature
            for feature in numerical
            if feature != LEAKAGE_FEATURE
        ]

    selected = numerical + categorical

    if len(selected) != len(set(selected)):
        raise ValueError("Duplicate feature names detected.")

    if not include_duration and LEAKAGE_FEATURE in selected:
        raise ValueError("Duration must not be included in Model B.")

    if not selected:
        raise ValueError("No input features selected.")

    return numerical, categorical


def build_preprocessor(
    X: pd.DataFrame,
    include_duration: bool = True,
) -> ColumnTransformer:

    numerical, categorical = get_feature_columns(
        X,
        include_duration=include_duration,
    )

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="unknown",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


def select_features(
    X: pd.DataFrame,
    include_duration: bool = True,
) -> pd.DataFrame:

    numerical, categorical = get_feature_columns(
        X,
        include_duration=include_duration,
    )

    return X[numerical + categorical].copy()


if __name__ == "__main__":
    print("PREPROCESSING_MODULE_READY")
