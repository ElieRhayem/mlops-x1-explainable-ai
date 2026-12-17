# X1 — Explainable AI: Global Explanations Reveal Leakage

**Course:** Machine Learning Operations (MLOps)
**Project:** X1 — Explainable AI
**Domain:** Banking / Marketing Analytics
**Dataset:** UCI Bank Marketing (Dataset ID: 222)
**Algorithm:** Gradient Boosting Classifier
**Explainability Methods:** Permutation Importance, Partial Dependence Plots (PDP), and Individual Conditional Expectation (ICE)

---

## 1. Project Overview

This project investigates how global explainability techniques can reveal data leakage in machine learning models.

The application scenario is a Portuguese bank that wants to predict whether a client will subscribe to a term deposit. The objective is to identify potential customers before contacting them through a marketing campaign.

The central problem is that the dataset contains a feature called `duration`, representing the length of a telephone call. Although this feature can significantly improve predictive performance, its value is only known after the call has finished.

Using this feature for pre-call prediction introduces temporal data leakage.

To investigate this issue, two Gradient Boosting models are developed and compared:

- **Model A — All Features:** Uses all 16 original input features, including `duration`.
- **Model B — Without Duration:** Uses 15 input features after removing `duration`.

Both models are evaluated using the same stratified training and testing split. Their performance is tracked through MLflow, and explainability techniques are used to identify the features driving their predictions.

The project also includes a FastAPI inference service, individual prediction explanations, prediction monitoring, Docker deployment, and automated CI validation through GitHub Actions.

## 2. Project Objectives

The main objectives are:

1. Download and prepare the UCI Bank Marketing dataset.
2. Create reproducible stratified training and testing datasets.
3. Train two Gradient Boosting models with different feature configurations.
4. Track experiments, metrics, parameters, and model versions using MLflow.
5. Apply permutation importance to identify influential features.
6. Use PDP and ICE to investigate average and individual prediction behavior.
7. Demonstrate how `duration` creates temporal data leakage.
8. Deploy an inference service using FastAPI.
9. Provide individual explanations through an `/explain` endpoint.
10. Record prediction activity and expose monitoring information.
11. Containerize the application using Docker Compose.
12. Automate code-quality checks, tests, and Docker image builds through GitHub Actions.

## 3. Dataset

The project uses the **Bank Marketing** dataset from the UCI Machine Learning Repository.

- Dataset ID: 222
- Dataset variant: `bank-full`
- Total records: 45,211
- Input features: 16
- Target: `y`
- Target values: `yes` and `no`

The target indicates whether the client subscribed to a term deposit.

Dataset source:

https://archive.ics.uci.edu/dataset/222/bank+marketing

The dataset is downloaded programmatically using the `ucimlrepo` Python package.

### 3.1 Data Splitting

The dataset is divided using a stratified 80/20 split.

| Parameter | Value |
|---|---:|
| Training proportion | 80% |
| Testing proportion | 20% |
| Random seed | 42 |
| Training records | 36,168 |
| Testing records | 9,043 |

Stratification preserves the original target distribution across both subsets.

The split manifest and SHA-256 checksums support reproducibility verification.

## 4. Machine Learning Models

Both models use `GradientBoostingClassifier` with the following configuration:

| Parameter | Value |
|---|---:|
| Number of estimators | 100 |
| Learning rate | 0.1 |
| Maximum depth | 3 |
| Subsample | 1.0 |
| Random state | 42 |

### 4.1 Model A — All Features

Model A uses all 16 original input features, including `duration`.

Its purpose is to establish the performance obtained when the model has access to all available dataset features.

### 4.2 Model B — Without Duration

Model B excludes `duration` and uses the remaining 15 features.

This model represents a more realistic pre-call prediction scenario because it does not depend on information generated after the marketing call.

## 5. Explainability Methodology

Two complementary explainability approaches are implemented.

### 5.1 Permutation Importance

Permutation importance measures the reduction in model performance when a feature's values are randomly shuffled.

The implementation:

- Uses the testing dataset.
- Uses ROC-AUC as the evaluation metric.
- Performs 20 permutation repetitions.
- Reports mean importance and standard deviation.
- Generates CSV reports and visualizations.

A larger decrease in ROC-AUC indicates that the model relies more heavily on the corresponding feature.

**Main finding:**

For Model A, `duration` is overwhelmingly the most important feature, with a mean ROC-AUC decrease of approximately 0.2193.

After removing duration, `month` and `contact` become the most influential features in Model B.

### 5.2 Partial Dependence Plots (PDP)

PDP illustrates the average effect of changing a feature on the model's predicted subscription probability while averaging over other features.

The analysis investigates:

- `duration`
- `pdays`
- `month`

### 5.3 Individual Conditional Expectation (ICE)

ICE examines how predictions change for individual observations as a selected feature varies.

Unlike PDP, which presents an average relationship, ICE exposes differences between individual prediction responses.

PDP and ICE are used together to investigate both average model behavior and individual-level variation.

### 5.4 Main Explainability Findings

The experiment demonstrates that:

- Model A relies overwhelmingly on `duration`.
- Duration is unavailable when the bank must decide whom to contact.
- Model A therefore suffers from temporal data leakage for the intended pre-call prediction task.
- Removing duration substantially reduces predictive performance.
- Model B relies primarily on campaign timing, contact method, and previous campaign outcomes.

These results demonstrate why predictive performance alone is insufficient to establish that a model is operationally reliable.

## 6. Experimental Results

The following results were obtained using the same stratified testing dataset.

| Metric | Model A | Model B |
|---|---:|---:|
| Accuracy | 90.55% | 89.43% |
| ROC-AUC | 92.40% | 80.21% |
| Average Precision | 59.76% | 46.00% |
| Input features | 16 | 15 |
| Duration included | Yes | No |

Model A achieves a higher ROC-AUC, but this performance is partly explained by the availability of call duration.

Model B provides a more realistic assessment of pre-call prediction performance.

The difference illustrates how a feature can improve evaluation metrics while making the model unsuitable for its intended operational use.

## 7. MLflow Experiment Tracking and Model Registry

MLflow is used to manage the experiment lifecycle.

The experiment is named:

`x1-bank-marketing-leakage`

The registered model is:

`X1_BankMarketing_GradientBoosting`

MLflow tracks:

- Model parameters.
- Evaluation metrics.
- Training runs.
- Model artifacts.
- Classification reports.
- Confusion matrix information.
- Explainability figures and CSV files.
- Registered model versions.

Both models are registered separately as versions of the same registered model.

The experiment also preserves the relationship between each model version and its corresponding explainability artifacts.

## 8. Application Architecture

The project follows a modular architecture.

### Main Components

| Component | Responsibility |
|---|---|
| Data acquisition | Downloads the UCI dataset |
| Data preparation | Creates reproducible train/test splits |
| Preprocessing | Handles numerical and categorical features |
| Training | Trains and evaluates both models |
| Explainability | Generates permutation importance, PDP, and ICE |
| MLflow | Tracks experiments and model versions |
| FastAPI | Provides inference and explanation endpoints |
| SQLite | Stores prediction monitoring records |
| Docker Compose | Orchestrates the application services |
| GitHub Actions | Automates CI validation |

### Project Structure

```text
mlops-x1-explainable-ai/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── artifacts/
│   ├── figures/
│   │   └── explainability/
│   └── reports/
│       └── explainability/
│
├── backups/
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── train.csv
│       ├── test.csv
│       └── split_manifest.json
│
├── docker/
│   ├── api.Dockerfile
│   └── mlflow.Dockerfile
│
├── models/
│   ├── model_a_all_features/
│   └── model_b_without_duration/
│
├── notebooks/
│
├── scripts/
│   └── verify_registry.py
│
├── src/
│   └── x1/
│       ├── api/
│       │   ├── main.py
│       │   └── schemas.py
│       │
│       ├── download_data.py
│       ├── explore_data.py
│       ├── preprocessing.py
│       ├── split_data.py
│       ├── validate_preprocessing.py
│       ├── train.py
│       ├── explain.py
│       ├── migrate_mlflow.py
│       └── monitoring.py
│
├── tests/
│   └── test_api.py
│
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
├── .dockerignore
├── .gitignore
└── README.md
```

## 9. Installation and Environment Setup

### Prerequisites

- Python 3.11
- Git
- Docker Desktop
- Docker Compose

### 9.1 Clone the Repository

```powershell
git clone https://github.com/ElieRhayem/mlops-x1-explainable-ai.git

cd mlops-x1-explainable-ai
```

### 9.2 Create a Virtual Environment

```powershell
py -3.11 -m venv .venv

.\.venv\Scripts\Activate.ps1
```

### 9.3 Install Dependencies

```powershell
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

Verify the environment:

```powershell
python -m pip check
```

## 10. Reproducing the Machine Learning Experiments

The following commands reproduce the main data preparation, training, and explainability workflow.

### Step 1 — Download the Dataset

```powershell
python -m src.x1.download_data
```

The dataset is saved to:

`data/raw/bank-full.csv`

### Step 2 — Split the Dataset

```powershell
python -m src.x1.split_data
```

This generates:

- `data/processed/train.csv`
- `data/processed/test.csv`
- `data/processed/split_manifest.json`

### Step 3 — Validate Preprocessing

```powershell
python -m src.x1.validate_preprocessing
```

This checks the preprocessing pipelines for both model variants, including transformed feature dimensions and invalid numerical values.

### Step 4 — Train Both Models

```powershell
python -m src.x1.train
```

This trains Model A and Model B, evaluates them, logs their metrics to MLflow, and registers the resulting models.

### Step 5 — Generate Explainability Results

```powershell
python -m src.x1.explain
```

This calculates permutation importance and generates PDP/ICE explanations for both models.

The generated results are saved under `artifacts/` and logged as MLflow artifacts.

**Note:** Re-running training and explainability creates additional MLflow runs and potentially new registered model versions.

## 11. MLflow Interface

To launch the complete Docker-based application, use Docker Compose as described in the next section.

The MLflow interface is accessible at:

http://localhost:5000

The interface allows inspection of experiment runs, recorded metrics, parameters, and registered models.

## 12. Docker Deployment

The project uses Docker Compose to orchestrate two services:

| Service | Container | Port |
|---|---|---:|
| MLflow | x1-mlflow | 5000 |
| FastAPI | x1-api | 8000 |

The MLflow service includes a health check. The API service waits until MLflow becomes healthy before starting.

### 12.1 Build and Start Services

From the repository root:

```powershell
docker compose up -d --build
```

### 12.2 Verify Container Status

```powershell
docker compose ps
```

Both services should be running, with MLflow reporting a healthy status.

### 12.3 Check MLflow

```powershell
Invoke-RestMethod http://localhost:5000/health
```

### 12.4 Check the API

```powershell
Invoke-RestMethod http://localhost:8000/health
```

The API health response reports the service status and loaded model variants.

### 12.5 Stop Services

```powershell
docker compose down
```

Docker volumes and bind-mounted data directories preserve the configured persistent data between container restarts.

## 13. FastAPI Inference and Explainability

The inference service is implemented using FastAPI.

### 13.1 Swagger Documentation

The interactive API documentation is available at:

http://localhost:8000/docs

It allows users to inspect the available endpoints, provide input data, execute requests, and examine JSON responses.

### 13.2 Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks service health and loaded models |
| POST | `/explain` | Generates a prediction and individual explanation |
| GET | `/monitoring/summary` | Returns prediction monitoring statistics |

### 13.3 Model Variants

The `/explain` endpoint supports two model variants:

- `model_a_all_features`
- `model_b_without_duration`

Model B is the default variant.

Model A requires a duration value because it was trained with all 16 features. Model B does not require duration.

### 13.4 Example Request

The following example uses Model B:

```json
{
  "model_variant": "model_b_without_duration",
  "age": 35,
  "job": "management",
  "marital": "married",
  "education": "tertiary",
  "default": "no",
  "balance": 1000,
  "housing": "no",
  "loan": "no",
  "contact": "cellular",
  "day_of_week": 15,
  "month": "may",
  "campaign": 1,
  "pdays": -1,
  "previous": 0,
  "poutcome": "unknown"
}
```

The endpoint returns:

- Selected model variant.
- Binary prediction.
- Prediction label.
- Subscription probability.
- Individual explanation information.
- Computation time in milliseconds.

The individual explanation includes feature-level ICE profiles, allowing the effect of selected feature changes on the prediction to be examined.

## 14. Prediction Monitoring

A lightweight SQLite monitoring database records prediction activity.

The monitoring implementation stores information such as:

- Timestamp.
- Model variant.
- Prediction.
- Predicted probability.
- Computation time.

The monitoring database is persisted through the Docker-mounted directory:

`docker-data/monitoring/predictions.db`

The monitoring summary endpoint is:

http://localhost:8000/monitoring/summary

It provides:

- Total number of recorded predictions.
- Prediction counts by model variant.
- Average prediction probability.
- Average computation latency.
- Predicted positive and negative counts.
- Recent prediction records.

This provides basic visibility into inference activity.

## 15. Testing and Code Quality

Automated testing is implemented using `pytest`.

Code quality is checked using Ruff.

### Run Ruff

```powershell
ruff check src tests scripts
```

### Run Automated Tests

```powershell
python -m pytest -v
```

The API tests cover functionality such as:

- Health endpoint.
- Both model variants.
- Missing duration validation for Model A.
- Unknown model variant handling.
- Invalid input validation.
- Prediction and explanation responses.

The project was validated locally, with 15 API tests passing.

## 16. Continuous Integration — GitHub Actions

The project includes a GitHub Actions workflow:

`.github/workflows/ci.yml`

The workflow runs automatically on pushes and pull requests targeting `main`.

The pipeline performs the following operations:

1. Checks out the repository.
2. Sets up Python 3.11.
3. Installs the project dependencies.
4. Executes Ruff.
5. Runs the automated pytest suite.
6. Builds the Docker images.

A successful workflow indicates that the configured automated quality checks and Docker build have passed.

## 17. Final Conclusion

This project demonstrates that a machine learning model with high predictive performance is not necessarily suitable for real-world deployment.

The initial model achieves a ROC-AUC of approximately 0.9240, but explainability reveals that its predictions rely heavily on call duration, a feature that becomes available only after the call is completed.

By removing duration, the second model achieves a lower ROC-AUC of approximately 0.8021 but represents a more realistic pre-call prediction scenario.

Permutation importance identifies the most influential features, while PDP and ICE provide complementary insights into average and individual prediction behavior.

Beyond the machine learning experiments, the project implements an end-to-end MLOps workflow involving experiment tracking, model registration, explainability artifact management, API deployment, prediction monitoring, containerization, automated testing, and continuous integration.

The main lesson is that explainability is not only useful for understanding model predictions; it can also reveal fundamental problems in the data and assumptions underlying a machine learning system.

---

**Repository:** https://github.com/ElieRhayem/mlops-x1-explainable-ai

**Project title:** Global Explanations Reveal Leakage — Bank Marketing
