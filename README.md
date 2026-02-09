# Sentiment Analysis - MLOps Pipeline

Pipeline machine learning end-to-end untuk analisis sentimen review film IMDB. Project ini fokus ke **infrastruktur dan engineering**, bukan cuma bikin model.

## Apa yang ada di project ini

- Download dan preprocessing dataset IMDB (50K review → subset 5K)
- Training 3 model (Logistic Regression, Naive Bayes, SVM) dengan experiment tracking via MLflow
- REST API untuk prediksi sentimen pakai FastAPI
- Containerization pakai Docker
- CI/CD pipeline pakai GitHub Actions
- Unit testing pakai pytest

## Tech Stack

- Python, Scikit-learn, TF-IDF
- MLflow (experiment tracking)
- FastAPI + Uvicorn (model serving)
- Docker (containerization)
- GitHub Actions (CI/CD)
- Pytest + Ruff (testing & linting)

## Cara Jalankan

### 1. Clone & install
```bash
git clone https://github.com/m1neeS/sentiment-mlops.git
cd sentiment-mlops
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install datasets mlflow
```

### 2. Download data
```bash
python -m src.data.ingest
```

### 3. Preprocessing
```bash
python -m src.data.preprocess
```

### 4. Training
```bash
python -m src.training.train
```

Setelah training, buka MLflow dashboard:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Buka http://localhost:5000 untuk lihat perbandingan eksperimen.

### 5. Jalankan API
```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000 --reload
```

Buka http://localhost:8000/docs untuk Swagger UI.

Contoh request:
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"text\": \"This movie was amazing!\"}"
```

Response:
```json
{
  "sentiment": "positive",
  "confidence": 0.94,
  "label": 1
}
```

### 6. Docker
```bash
docker build -t sentiment-mlops .
docker run -p 8000:8000 sentiment-mlops
```

## Hasil Training

| Model | Val Accuracy | Val F1 |
|-------|-------------|--------|
| SVM | 0.860 | 0.860 |
| Logistic Regression | 0.852 | 0.852 |
| Naive Bayes | 0.834 | 0.834 |

Best model: **SVM** (F1: 0.860)

## Project Structure
```
sentiment-mlops/
├── .github/workflows/ci.yml    # CI/CD pipeline
├── config/config.yaml          # Konfigurasi project
├── src/
│   ├── data/
│   │   ├── ingest.py           # Download dataset
│   │   └── preprocess.py       # Bersihin & split data
│   ├── training/
│   │   └── train.py            # Training + MLflow tracking
│   ├── serving/
│   │   └── app.py              # FastAPI application
│   └── utils/
│       └── helpers.py          # Fungsi pembantu
├── tests/
│   └── test_pipeline.py        # Unit tests
├── Dockerfile
├── requirements.txt
└── pyproject.toml
```

## API Endpoints

| Method | Endpoint | Fungsi |
|--------|----------|--------|
| GET | /health | Health check |
| GET | /model-info | Info model yang aktif |
| POST | /predict | Prediksi sentimen |
| GET | /docs | Swagger UI |