
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 5000

CMD ["mlflow", "server", "--backend-store-uri", "sqlite:////mlflow-data/mlflow.db", "--artifacts-destination", "/mlflow-data/artifacts", "--serve-artifacts", "--host", "0.0.0.0", "--port", "5000"]
