# ============================================
# STEP 3: Training Model + Experiment Tracking
# ============================================
# File ini tugasnya:
# 1. Baca data yang sudah bersih (train/val/test)
# 2. Ubah teks jadi angka pakai TF-IDF
# 3. Latih 3 model berbeda
# 4. Catat semua eksperimen ke MLflow
# 5. Simpan model terbaik

# --- Import Library ---
import json                                  # Untuk simpan metadata sebagai file JSON
import joblib                                # Untuk simpan model ke file .pkl
import mlflow                                # Experiment tracking (catat semua eksperimen)
import mlflow.sklearn                        # MLflow khusus untuk model scikit-learn
import pandas as pd                          # Tabel data
from pathlib import Path

# Library untuk machine learning
from sklearn.feature_extraction.text import TfidfVectorizer   # Ubah teks → angka
from sklearn.linear_model import LogisticRegression            # Model 1
from sklearn.naive_bayes import MultinomialNB                  # Model 2
from sklearn.svm import LinearSVC                              # Model 3
from sklearn.metrics import accuracy_score, f1_score           # Ukur performa model

from src.utils.helpers import load_config, ensure_dirs


# Daftar model yang tersedia
# Kayak menu restoran — kita tinggal pilih mau pakai yang mana
MODEL_MENU = {
    "logistic_regression": LogisticRegression,
    "naive_bayes": MultinomialNB,
    "svm": LinearSVC,
}


def load_splits(config):
    """Baca data train/val/test yang sudah diproses."""
    processed_path = config["data"]["processed_data_path"]
    train = pd.read_csv(Path(processed_path) / "train.csv")
    val = pd.read_csv(Path(processed_path) / "val.csv")
    test = pd.read_csv(Path(processed_path) / "test.csv")
    print(f"Data dimuat — Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    return train, val, test


def evaluate_model(model, X, y_true):
    """
    Ukur performa model.
    
    Accuracy = berapa persen prediksi yang benar
    F1 Score = ukuran yang lebih seimbang (gabungan precision + recall)
    
    Contoh: accuracy 0.85 artinya model benar 85 dari 100 prediksi.
    """
    y_pred = model.predict(X)    # Minta model prediksi
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred, average="weighted"),
    }


def train_pipeline(config_path="config/config.yaml"):
    """
    Pipeline training lengkap:
    1. Baca data
    2. Ubah teks → angka (TF-IDF)
    3. Latih 3 model
    4. Catat ke MLflow
    5. Simpan model terbaik
    """
    config = load_config(config_path)
    ensure_dirs("models")

    # --- Setup MLflow ---
    # MLflow akan simpan catatan eksperimen di database lokal
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["training"]["experiment_name"])

    # --- 1. Baca Data ---
    train_df, val_df, test_df = load_splits(config)

    # --- 2. Ubah Teks → Angka (TF-IDF) ---
    print("\nMembuat TF-IDF vectorizer...")
    tfidf_config = config["training"]["tfidf"]
    vectorizer = TfidfVectorizer(
        max_features=tfidf_config["max_features"],     # Maks 10,000 kata unik
        ngram_range=tuple(tfidf_config["ngram_range"]), # Pakai 1 kata & 2 kata
        min_df=tfidf_config["min_df"],                  # Kata harus muncul minimal 2x
    )

    # fit_transform = belajar kosakata dari data train, lalu ubah jadi angka
    X_train = vectorizer.fit_transform(train_df["text_clean"])
    # transform = ubah data val & test pakai kosakata yang SAMA
    X_val = vectorizer.transform(val_df["text_clean"])
    X_test = vectorizer.transform(test_df["text_clean"])

    # Label: 0 = negatif, 1 = positif
    y_train = train_df["label"]
    y_val = val_df["label"]
    y_test = test_df["label"]

    # Simpan vectorizer (nanti dipakai di API)
    vectorizer_path = config["serving"]["vectorizer_path"]
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Vectorizer tersimpan di: {vectorizer_path}")

    # --- 3. Latih Model Satu Per Satu ---
    best_model = None          # Simpan model terbaik
    best_model_name = None     # Nama model terbaik
    best_f1 = 0.0              # Skor F1 tertinggi sejauh ini

    for model_config in config["training"]["models"]:
        model_name = model_config["name"]        # misal: "logistic_regression"
        model_params = model_config["params"]    # misal: {"max_iter": 1000, "C": 1.0}

        print(f"\n{'='*50}")
        print(f"Training: {model_name}")

        # Ambil class model dari menu
        model_class = MODEL_MENU.get(model_name)
        if model_class is None:
            print(f"  Model tidak dikenal: {model_name}, skip")
            continue

        # --- 4. Catat Eksperimen ke MLflow ---
        # Setiap model punya "run" sendiri di MLflow
        with mlflow.start_run(run_name=model_name):

            # Catat parameter (pengaturan model)
            mlflow.log_param("model_name", model_name)
            for key, value in model_params.items():
                mlflow.log_param(key, value)

            # Latih model
            model = model_class(**model_params)   # Bikin model dengan parameter dari config
            model.fit(X_train, y_train)           # LATIH! Model belajar dari data training

            # Ukur performa di data validasi
            val_metrics = evaluate_model(model, X_val, y_val)
            print(f"  Val Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"  Val F1 Score: {val_metrics['f1_score']:.4f}")

            # Catat metrik ke MLflow
            for metric_name, metric_value in val_metrics.items():
                mlflow.log_metric(f"val_{metric_name}", metric_value)

            # Ukur juga di data test
            test_metrics = evaluate_model(model, X_test, y_test)
            for metric_name, metric_value in test_metrics.items():
                mlflow.log_metric(f"test_{metric_name}", metric_value)

            # Simpan model ke MLflow
            mlflow.sklearn.log_model(model, artifact_path="model")

            # Cek apakah ini model terbaik sejauh ini
            if val_metrics["f1_score"] > best_f1:
                best_f1 = val_metrics["f1_score"]
                best_model = model
                best_model_name = model_name

    # --- 5. Simpan Model Terbaik ---
    print(f"\n{'='*50}")
    print(f"MODEL TERBAIK: {best_model_name} (F1: {best_f1:.4f})")

    model_path = config["serving"]["model_path"]
    joblib.dump(best_model, model_path)
    print(f"Model tersimpan di: {model_path}")

    # Simpan info model ke file JSON
    metadata = {
        "model_name": best_model_name,
        "val_f1_score": round(best_f1, 4),
        "tfidf_max_features": config["training"]["tfidf"]["max_features"],
        "subset_size": config["data"]["subset_size"],
    }
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata tersimpan di: models/metadata.json")


# --- Jalankan! ---
if __name__ == "__main__":
    train_pipeline()
    print("Selesai!")