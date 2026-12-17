
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow.tracking import MlflowClient
from sklearn.inspection import permutation_importance
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import roc_auc_score

from src.x1.preprocessing import (
    PROJECT_ROOT,
    load_splits,
    select_features,
)


MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

REGISTERED_MODEL_NAME = "X1_BankMarketing_GradientBoosting"

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "figures" / "explainability"
REPORT_DIR = PROJECT_ROOT / "artifacts" / "reports" / "explainability"

RANDOM_SEED = 42
N_REPEATS = 20

EXPLANATION_FEATURES = [
    "duration",
    "pdays",
    "month",
]


def configure_mlflow():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)

def get_registered_models(client):
    versions = client.search_model_versions(
        f"name='{REGISTERED_MODEL_NAME}'"
    )

    model_mapping = {}

    for version in versions:
        run = client.get_run(version.run_id)
        variant = run.data.tags.get("model_variant")

        if variant:
            model_mapping[variant] = {
                "version": version.version,
                "run_id": version.run_id,
            }

    required = {
        "model_a_all_features",
        "model_b_without_duration",
    }

    if not required.issubset(model_mapping):
        raise RuntimeError(
            f"Expected model variants {required}, "
            f"found {set(model_mapping)}"
        )

    return model_mapping

def generate_permutation_importance(
    model,
    X_test,
    y_test,
    model_name,
):
    print("\nCalculating permutation importance...")

    result = permutation_importance(
        estimator=model,
        X=X_test,
        y=y_test,
        scoring="roc_auc",
        n_repeats=N_REPEATS,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values(
        "importance_mean",
        ascending=False,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = REPORT_DIR / f"{model_name}_permutation_importance.csv"

    importance_df.to_csv(csv_path, index=False)

    # Plot the 15 most important features.
    top = importance_df.head(15).sort_values(
        "importance_mean",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_std"],
        capsize=3,
    )

    ax.axvline(0, linewidth=1)
    ax.set_title(f"Permutation Importance - {model_name}")
    ax.set_xlabel("Decrease in ROC-AUC after permutation")
    ax.set_ylabel("Feature")

    fig.tight_layout()

    plot_path = OUTPUT_DIR / f"{model_name}_permutation_importance.png"

    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    return importance_df, csv_path, plot_path



def generate_pdp_ice(
    model,
    X_test,
    model_name,
):
    print("\nGenerating PDP and ICE explanations...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    available_features = [
        feature
        for feature in EXPLANATION_FEATURES
        if feature in X_test.columns
    ]

    for feature in available_features:
        print(f"Generating PDP/ICE for {feature}...")

        fig, ax = plt.subplots(figsize=(10, 6))

        plot_path = (
            OUTPUT_DIR
            / f"{model_name}_pdp_ice_{feature}.png"
        )

        # Numerical features: use sklearn PDP + ICE.
        if feature != "month":

            PartialDependenceDisplay.from_estimator(
                estimator=model,
                X=X_test,
                features=[feature],
                kind="both",
                subsample=200,
                random_state=RANDOM_SEED,
                grid_resolution=20,
                response_method="predict_proba",
                ax=ax,
            )

            ax.set_title(
                f"PDP and ICE - {feature} - {model_name}"
            )

        # Categorical month: calculate PDP and ICE manually.
        else:

            print(
                "Using custom categorical PDP/ICE "
                "implementation for month..."
            )

            month_order = [
                "jan", "feb", "mar", "apr",
                "may", "jun", "jul", "aug",
                "sep", "oct", "nov", "dec",
            ]

            observed_months = set(
                X_test["month"].dropna().unique()
            )

            months = [
                month
                for month in month_order
                if month in observed_months
            ]

            if not months:
                raise ValueError(
                    "No valid month categories found."
                )

            # Select a reproducible sample of observations.
            sample = X_test.sample(
                n=min(200, len(X_test)),
                random_state=RANDOM_SEED,
            ).copy()

            individual_predictions = []

            for month in months:

                modified_data = sample.copy()

                modified_data["month"] = month

                probabilities = model.predict_proba(
                    modified_data
                )[:, 1]

                individual_predictions.append(
                    probabilities
                )

            # Shape: observations x month categories.
            individual_predictions = np.column_stack(
                individual_predictions
            )

            # ICE: individual prediction curves.
            for row in individual_predictions:
                ax.plot(
                    range(len(months)),
                    row,
                    color="gray",
                    alpha=0.10,
                    linewidth=0.8,
                )

            # PDP: average prediction across observations.
            average_predictions = (
                individual_predictions.mean(axis=0)
            )

            ax.plot(
                range(len(months)),
                average_predictions,
                color="red",
                linewidth=3,
                marker="o",
                label="Partial Dependence (PDP)",
            )

            ax.set_xticks(range(len(months)))
            ax.set_xticklabels(months)

            ax.set_xlabel("Month")
            ax.set_ylabel(
                "Predicted subscription probability"
            )

            ax.set_title(
                f"Categorical PDP and ICE - month - {model_name}"
            )

            ax.legend()

        fig.tight_layout()

        fig.savefig(
            plot_path,
            dpi=160,
        )

        plt.close(fig)

        print(f"Saved: {plot_path}")

def explain_model(
    client,
    model_name,
    model_info,
    X_test,
    y_test,
):
    version = model_info["version"]
    run_id = model_info["run_id"]

    print("\n" + "=" * 65)
    print(f"EXPLAINING {model_name.upper()}")
    print(f"Registry version: {version}")
    print("=" * 65)

    model_uri = (
        f"models:/{REGISTERED_MODEL_NAME}/{version}"
    )

    model = mlflow.sklearn.load_model(model_uri)

    include_duration = model_name == "model_a_all_features"

    X_selected = select_features(
        X_test,
        include_duration=include_duration,
    )

    baseline_auc = roc_auc_score(
        y_test,
        model.predict_proba(X_selected)[:, 1],
    )

    print(f"Test ROC-AUC: {baseline_auc:.6f}")

    importance_df, csv_path, plot_path = (
        generate_permutation_importance(
            model,
            X_selected,
            y_test,
            model_name,
        )
    )

    print("\nTOP 10 FEATURES")

    print(
        importance_df.head(10).to_string(index=False)
    )

    generate_pdp_ice(
        model,
        X_selected,
        model_name,
    )

    # Log explanation artifacts to the original training run.
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric(
            "explanation_baseline_roc_auc",
            float(baseline_auc),
        )

        mlflow.log_param(
            "permutation_repeats",
            N_REPEATS,
        )

        mlflow.log_artifact(
            str(csv_path),
            artifact_path="explainability",
        )

        mlflow.log_artifact(
            str(plot_path),
            artifact_path="explainability",
        )

        model_figures = list(
            OUTPUT_DIR.glob(f"{model_name}_pdp_ice_*.png")
        )

        for figure in model_figures:
            mlflow.log_artifact(
                str(figure),
                artifact_path="explainability",
            )

        client.set_model_version_tag(
            REGISTERED_MODEL_NAME,
            version,
            "explainability_status",
            "completed",
        )

    print(f"\nMLflow run: {run_id}")
    print(f"Registry version: {version}")
    print("EXPLANATION_LOGGING_SUCCESSFUL")


def main():
    configure_mlflow()

    client = MlflowClient(
        tracking_uri=TRACKING_URI,
        registry_uri=TRACKING_URI,
    )

    print("Loading test dataset...")

    _, _, X_test, y_test = load_splits()

    print("Finding registered model versions...")

    model_mapping = get_registered_models(client)

    print("\nMODEL VERSIONS")

    print(json.dumps(model_mapping, indent=4))

    for model_name, model_info in model_mapping.items():
        explain_model(
            client=client,
            model_name=model_name,
            model_info=model_info,
            X_test=X_test,
            y_test=y_test,
        )

    print("\n" + "=" * 65)
    print("EXPLAINABILITY_COMPLETED_SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
