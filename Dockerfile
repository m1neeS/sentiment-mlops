# ============================================
# Dockerfile untuk Sentiment Analysis API
# ============================================

FROM python:3.11-slim

WORKDIR /app

# Copy dan install dependencies pakai requirements.txt
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy semua file project
COPY src/ src/
COPY config/ config/
COPY models/ models/

# Buka port 8000
EXPOSE 8000

# Jalankan API
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]