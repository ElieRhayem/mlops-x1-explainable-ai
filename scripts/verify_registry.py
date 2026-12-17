
from mlflow.tracking import MlflowClient

TRACKING_URI = "http://mlflow:5000"

MODEL_NAME = "X1_BankMarketing_GradientBoosting"


def main():
    client = MlflowClient(tracking_uri=TRACKING_URI)

    print("Checking MLflow registry...")

    model = client.get_registered_model(MODEL_NAME)

    print(f"\nMODEL: {model.name}")

    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )

    print(f"REGISTERED VERSIONS: {len(versions)}")

    for version in sorted(versions, key=lambda item: int(item.version)):
        print(f"\nVersion: {version.version}")
        print(f"Run ID: {version.run_id}")
        print(f"Status: {version.status}")

    assert len(versions) == 2, "Expected exactly two versions."

    assert all(
        version.status == "READY"
        for version in versions
    ), "One or more model versions are not READY."

    print("\nREGISTRY_VERIFICATION_SUCCESSFUL")


if __name__ == "__main__":
    main()
