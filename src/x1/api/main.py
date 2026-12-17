
import time
from contextlib import asynccontextmanager
from pathlib import Path
import mlflow
import mlflow.sklearn
import pandas as pd

from fastapi import FastAPI, HTTPException, Request

from src.x1.api.schemas import (
    ExplanationRequest,
    ExplanationResponse,
)
from src.x1.preprocessing import select_features
from src.x1.monitoring import (
    initialize_monitoring_db,
    log_prediction,
    get_monitoring_summary,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_NAME = "X1_BankMarketing_GradientBoosting"

MODEL_PATHS = {
    "model_a_all_features": (
        PROJECT_ROOT / "models" / "model_a_all_features"
    ),
    "model_b_without_duration": (
        PROJECT_ROOT / "models" / "model_b_without_duration"
    ),
}

MODEL_NAME = "X1_BankMarketing_GradientBoosting"

MODEL_VERSIONS = {
    "model_a_all_features": "1",
    "model_b_without_duration": "2",
}

IMPORTANCE_DIR = (
    PROJECT_ROOT / "artifacts" / "reports" / "explainability"
)

TRAIN_FILE = PROJECT_ROOT / "data" / "processed" / "train.csv"


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading portable models...")

    app.state.models = {}

    for variant, model_path in MODEL_PATHS.items():

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        app.state.models[variant] = (
            mlflow.sklearn.load_model(str(model_path))
        )

        print(f"Loaded {variant}")

    app.state.importance = {}

    for variant in MODEL_PATHS:

        path = IMPORTANCE_DIR / (
            f"{variant}_permutation_importance.csv"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Permutation importance missing: {path}"
            )

        app.state.importance[variant] = pd.read_csv(path)

    app.state.train_data = pd.read_csv(TRAIN_FILE)

    print("ALL_MODELS_AND_EXPLANATIONS_LOADED")

    initialize_monitoring_db()

    print("PREDICTION_MONITORING_INITIALIZED")

    yield

    app.state.models.clear()


app = FastAPI(
    title="X1 Explainable AI Service",
    description=(
        "Bank Marketing subscription prediction "
        "with global and individual explanations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request):
    return {
        "status": "healthy",
        "loaded_models": list(request.app.state.models.keys()),
    }

@app.get("/monitoring/summary")
def monitoring_summary():

    return get_monitoring_summary()

def get_ice_profile(
    model,
    row: pd.DataFrame,
    train_data: pd.DataFrame,
    feature: str,
) -> dict:

    if feature == "month":
        month_order = [
            "jan", "feb", "mar", "apr",
            "may", "jun", "jul", "aug",
            "sep", "oct", "nov", "dec",
        ]

        observed = set(train_data["month"].dropna().unique())

        values = [
            month for month in month_order
            if month in observed
        ]

    else:
        quantiles = train_data[feature].quantile(
            [0.10, 0.25, 0.50, 0.75, 0.90]
        )

        values = sorted(
            set(quantiles.round().astype(int).tolist())
        )

        if feature == "pdays" and -1 in train_data[feature].values:
            values = sorted(set(values + [-1]))

    predictions = []

    for value in values:
        modified = row.copy()
        modified[feature] = value

        probability = float(
            model.predict_proba(modified)[0, 1]
        )

        predictions.append(probability)

    return {
        "feature": feature,
        "values": values,
        "subscription_probabilities": predictions,
    }


@app.post(
    "/explain",
    response_model=ExplanationResponse,
)
def explain(
    payload: ExplanationRequest,
    request: Request,
):

    start_time = time.perf_counter()

    variant = payload.model_variant

    if variant not in request.app.state.models:
        raise HTTPException(
            status_code=400,
            detail="Unknown model variant.",
        )

    if (
        variant == "model_a_all_features"
        and payload.duration is None
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                "Model A requires duration because "
                "it was trained with all 16 features."
            ),
        )

    model = request.app.state.models[variant]

    input_data = payload.model_dump(
        exclude={"model_variant"},
    )

    row = pd.DataFrame([input_data])

    include_duration = variant == "model_a_all_features"

    X = select_features(
        row,
        include_duration=include_duration,
    )

    probability = float(
        model.predict_proba(X)[0, 1]
    )

    prediction = int(probability >= 0.5)

    # Individual ICE explanations.
    features_to_explain = ["pdays", "month"]

    if include_duration:
        features_to_explain.insert(0, "duration")

    ice_results = {}

    for feature in features_to_explain:
        ice_results[feature] = get_ice_profile(
            model=model,
            row=X,
            train_data=request.app.state.train_data,
            feature=feature,
        )

    # Global permutation importance for context.
    importance_df = request.app.state.importance[variant]

    top_features = importance_df.head(5)

    global_importance = [
        {
            "feature": item["feature"],
            "importance_mean": float(item["importance_mean"]),
            "importance_std": float(item["importance_std"]),
        }
        for item in top_features.to_dict(orient="records")
    ]

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000

    log_prediction(
        model_variant=variant,
        prediction=prediction,
        probability=probability,
        computation_time_ms=round(elapsed_ms, 3),
    )

    return ExplanationResponse(
        model_variant=variant,
        prediction=prediction,
        prediction_label=(
            "yes" if prediction == 1 else "no"
        ),
        subscription_probability=probability,
        explanation={
            "individual_ice": ice_results,
            "global_permutation_importance": global_importance,
            "interpretation": (
                "ICE shows how this customer's predicted "
                "subscription probability changes when "
                "one feature is varied while the other "
                "features remain fixed. Global permutation "
                "importance summarizes overall model reliance."
            ),
        },
        computation_time_ms=round(elapsed_ms, 3),
    )
