
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_NAME = "X1_BankMarketing_GradientBoosting"
EXPERIMENT_NAME = "x1-bank-marketing-leakage"

SOURCE_DB = PROJECT_ROOT / "mlflow.db"

SOURCE_URI = f"sqlite:///{SOURCE_DB.as_posix()}"

TARGET_URI = "http://localhost:5000"

MODELS = [
    {
        "name": "model_a_all_features",
        "source_run_id": "ee8932d061614e7aaf75d9a4a803b4c0",
    },
    {
        "name": "model_b_without_duration",
        "source_run_id": "4f76b6a467a249e2af40bb9250f53b34",
    },
]


def copy_artifacts(
    source_client,
    target_client,
    source_run_id,
    target_run_id,
):
    """Copy all original run artifacts except the model itself."""

    def collect_files(path=""):
        for item in source_client.list_artifacts(
            source_run_id, path
        ):
            if item.is_dir:
                yield from collect_files(item.path)
            elif not (
                item.path == "model"
                or item.path.startswith("model/")
            ):
                yield item.path

    copied = 0

    with tempfile.TemporaryDirectory() as temp_dir:
        for artifact_path in collect_files():
            local_path = source_client.download_artifacts(
                source_run_id,
                artifact_path,
                dst_path=temp_dir,
            )

            parent = str(Path(artifact_path).parent)

            target_client.log_artifact(
                target_run_id,
                local_path,
                artifact_path=(
                    None if parent == "." else parent
                ),
            )

            copied += 1

    return copied


def main():
    if not SOURCE_DB.exists():
        raise FileNotFoundError(
            f"Original MLflow database missing: {SOURCE_DB}"
        )

    print("=" * 65)
    print("X1 MLFLOW MIGRATION")
    print("=" * 65)

    # 1. Connect to the original local MLflow environment.
    mlflow.set_tracking_uri(SOURCE_URI)
    mlflow.set_registry_uri(SOURCE_URI)

    source_client = MlflowClient(
        tracking_uri=SOURCE_URI
    )

    print("\nLoading original models...")

    loaded_models = []

    for item in MODELS:
        run_id = item["source_run_id"]

        source_run = source_client.get_run(run_id)

        model = mlflow.sklearn.load_model(
            f"runs:/{run_id}/model"
        )

        loaded_models.append(
            {
                **item,
                "model": model,
                "source_run": source_run,
            }
        )

        print(f"Loaded: {item['name']}")
        print(f"Original run: {run_id}")

    # 2. Connect to Docker MLflow.
    mlflow.set_tracking_uri(TARGET_URI)
    mlflow.set_registry_uri(TARGET_URI)

    target_client = MlflowClient(
        tracking_uri=TARGET_URI
    )

    # Never overwrite an existing registry.
    existing = target_client.search_registered_models(
        filter_string=f"name='{MODEL_NAME}'"
    )

    if existing:
        raise RuntimeError(
            "Target model registry is not empty. "
            "Migration stopped to prevent duplicate versions."
        )

    experiment = mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    print("\nTarget MLflow connected.")
    print("Experiment:", experiment.name)

    # 3. Migrate models in the required order.
    for item in loaded_models:
        variant = item["name"]
        source_run = item["source_run"]
        source_run_id = item["source_run_id"]

        print("\n" + "=" * 65)
        print("MIGRATING:", variant)
        print("=" * 65)

        with mlflow.start_run(
            run_name=f"docker-migration-{variant}"
        ) as active_run:

            target_run_id = active_run.info.run_id

            # Preserve original parameters.
            for key, value in source_run.data.params.items():
                mlflow.log_param(key, value)

            # Preserve original metrics.
            for key, value in source_run.data.metrics.items():
                mlflow.log_metric(key, value)

            # Preserve user-defined tags.
            for key, value in source_run.data.tags.items():
                if not key.startswith("mlflow."):
                    mlflow.set_tag(key, value)

            mlflow.set_tag(
                "migration.source_run_id",
                source_run_id,
            )

            mlflow.set_tag(
                "migration.source_system",
                "local_windows_mlflow",
            )

            # Register the model in Docker MLflow.
            mlflow.sklearn.log_model(
                sk_model=item["model"],
                artifact_path="model",
                registered_model_name=MODEL_NAME,
            )

            # Copy the remaining original artifacts.
            copied = copy_artifacts(
                source_client,
                target_client,
                source_run_id,
                target_run_id,
            )

        print("Original run:", source_run_id)
        print("New run:", target_run_id)
        print("Additional artifacts copied:", copied)
        print("MODEL_MIGRATION_SUCCESSFUL")

    # 4. Verify registry versions.
    print("\n" + "=" * 65)
    print("TARGET MODEL REGISTRY")
    print("=" * 65)

    versions = target_client.search_model_versions(
        filter_string=f"name='{MODEL_NAME}'"
    )

    for version in sorted(
        versions,
        key=lambda item: int(item.version),
    ):
        print(
            f"Version {version.version} | "
            f"Run ID: {version.run_id}"
        )

    if len(versions) != 2:
        raise RuntimeError(
            f"Expected 2 registered versions, found {len(versions)}"
        )

    print("\nMLFLOW_MIGRATION_COMPLETED_SUCCESSFULLY")


if __name__ == "__main__":
    main()
