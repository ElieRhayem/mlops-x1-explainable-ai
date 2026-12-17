
import numpy as np

from src.x1.preprocessing import (
    build_preprocessor,
    load_splits,
    select_features,
)


def main() -> None:
    print("Loading train/test splits...")

    X_train, y_train, X_test, y_test = load_splits()

    print("\nValidating target...")
    print(f"Training target shape: {y_train.shape}")
    print(f"Testing target shape: {y_test.shape}")

    if not set(y_train.unique()).issubset({0, 1}):
        raise ValueError("Invalid training target.")

    if not set(y_test.unique()).issubset({0, 1}):
        raise ValueError("Invalid testing target.")

    for include_duration, model_name in [
        (True, "MODEL_A"),
        (False, "MODEL_B"),
    ]:
        print(f"\n========== {model_name} ==========")

        X_train_selected = select_features(
            X_train,
            include_duration=include_duration,
        )

        X_test_selected = select_features(
            X_test,
            include_duration=include_duration,
        )

        if include_duration:
            assert "duration" in X_train_selected.columns
            assert "duration" in X_test_selected.columns
        else:
            assert "duration" not in X_train_selected.columns
            assert "duration" not in X_test_selected.columns

        preprocessor = build_preprocessor(
            X_train,
            include_duration=include_duration,
        )

        print("Fitting preprocessing on training data...")

        X_train_transformed = preprocessor.fit_transform(
            X_train_selected
        )

        print("Transforming test data...")

        X_test_transformed = preprocessor.transform(
            X_test_selected
        )

        assert X_train_transformed.shape[0] == len(X_train)
        assert X_test_transformed.shape[0] == len(X_test)

        assert (
            X_train_transformed.shape[1]
            == X_test_transformed.shape[1]
        )

        assert np.isfinite(X_train_transformed).all()
        assert np.isfinite(X_test_transformed).all()

        print(f"Original training shape: {X_train_selected.shape}")
        print(f"Original testing shape: {X_test_selected.shape}")

        print(f"Transformed training shape: {X_train_transformed.shape}")
        print(f"Transformed testing shape: {X_test_transformed.shape}")

        print(
            "Transformed features:",
            X_train_transformed.shape[1],
        )

        print("No NaN or infinite values detected.")
        print(f"{model_name}_PREPROCESSING_SUCCESSFUL")

    print("\nPREPROCESSING_VALIDATION_SUCCESSFUL")


if __name__ == "__main__":
    main()
