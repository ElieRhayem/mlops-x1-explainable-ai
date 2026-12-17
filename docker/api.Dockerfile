
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

COPY models/ ./models/

COPY scripts/ ./scripts/

COPY data/processed/train.csv ./data/processed/train.csv

COPY artifacts/reports/explainability/ ./artifacts/reports/explainability/

EXPOSE 8000

CMD ["uvicorn", "src.x1.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
