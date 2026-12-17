
import json

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.x1.preprocessing import (
    PROJECT_ROOT,
    build_preprocessor,
    load_splits,
    select_features,
)


MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

EXPERIMENT_NAME = "x1-bank-marketing-leakage"
REGISTERED_MODEL_NAME = "X1_BankMarketing_GradientBoosting"

MODEL_CONFIG = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
    "subsample": 1.0,
    "random_state": 42,
}

MODELS = {
    "model_a_all_features": True,
    "model_b_without_duration": False,
}


def configure_mlflow() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    include_duration: bool,
) -> dict:

    print(f"\n{'=' * 65}")
    print(f"TRAINING {model_name.upper()}")
    print(f"{'=' * 65}")

    X_train_selected = select_features(
        X_train,
        include_duration=include_duration,
    )

    X_test_selected = select_features(
        X_test,
        include_duration=include_duration,
    )

    preprocessor = build_preprocessor(
        X_train,
        include_duration=include_duration,
    )

    classifier = GradientBoostingClassifier(
        **MODEL_CONFIG
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    print("Fitting model...")

    with mlflow.start_run(run_name=model_name) as run:

        mlflow.set_tags(
            {
                "model_variant": model_name,
                "includes_duration": str(include_duration).lower(),
                "dataset": "UCI Bank Marketing",
                "dataset_id": "222",
                "evaluation_split": "stratified_80_20",
            }
        )

        mlflow.log_params(MODEL_CONFIG)

        mlflow.log_params(
            {
                "include_duration": include_duration,
                "test_size": 0.20,
                "random_seed": 42,
                "algorithm": "GradientBoostingClassifier",
                "input_feature_count": X_train_selected.shape[1],
            }
        )

        pipeline.fit(X_train_selected, y_train)

        print("Generating test predictions...")

        y_probability = pipeline.predict_proba(
            X_test_selected
        )[:, 1]

        y_prediction = pipeline.predict(X_test_selected)

        metrics = {
            "roc_auc": roc_auc_score(y_test, y_probability),
            "average_precision": average_precision_score(
                y_test, y_probability
            ),
            "accuracy": accuracy_score(y_test, y_prediction),
        }

        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, float(metric_value))

        report = classification_report(
            y_test,
            y_prediction,
            target_names=["no", "yes"],
            output_dict=True,
            zero_division=0,
        )

        report_path = (
            PROJECT_ROOT
            / "artifacts"
            / "reports"
            / f"{model_name}_classification_report.json"
        )

        report_path.parent.mkdir(parents=True, exist_ok=True)

        report_path.write_text(
            json.dumps(report, indent=4),
            encoding="utf-8",
        )

        mlflow.log_artifact(str(report_path))

        confusion = confusion_matrix(y_test, y_prediction)

        confusion_path = (
            PROJECT_ROOT
            / "artifacts"
            / "reports"
            / f"{model_name}_confusion_matrix.json"
        )

        confusion_path.write_text(
            json.dumps(confusion.tolist(), indent=4),
            encoding="utf-8",
        )

        mlflow.log_artifact(str(confusion_path))

        # Register both variants as separate versions
        # of the same MLflow registered model.
        print("Registering model in MLflow...")

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            input_example=X_train_selected.head(5),
        )

        result = {
            "model_name": model_name,
            "run_id": run.info.run_id,
            "metrics": metrics,
            "training_records": len(X_train_selected),
            "testing_records": len(X_test_selected),
            "original_features": X_train_selected.shape[1],
            "duration_included": include_duration,
        }

        print("\nMODEL RESULTS")

        for name, value in metrics.items():
            print(f"{name}: {value:.6f}")

        print(f"MLflow run ID: {run.info.run_id}")

        return result


def main() -> None:
    print("Configuring MLflow...")
    configure_mlflow()

    print("Loading reproducible dataset split...")

    X_train, y_train, X_test, y_test = load_splits()

    results = []

    for model_name, include_duration in MODELS.items():
        result = train_model(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            model_name=model_name,
            include_duration=include_duration,
        )

        results.append(result)

    results_path = (
        PROJECT_ROOT
        / "artifacts"
        / "reports"
        / "model_comparison.json"
    )

    results_path.parent.mkdir(parents=True, exist_ok=True)

    results_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)

    for result in results:
        print(f"\n{result['model_name']}")

        for metric, value in result["metrics"].items():
            print(f"  {metric}: {value:.6f}")

    print("\nMODEL_TRAINING_COMPLETED_SUCCESSFULLY")
    print(f"Results saved to: {results_path}")
    print(f"MLflow database: {MLFLOW_DB}")


if __name__ == "__main__":
    main()
