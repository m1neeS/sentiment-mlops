# Bersihin data
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
from src.utils.helpers import load_config, ensure_dirs

def clean_text(text):
    """
    Bersihin satu teks review
    contoh:
        input:THis is GREAT MOVIE!
        output: this is great movie
    """

    # 1. Hapus HTML tags (misal <p>, <br>, <b>)
    #    re.sub = "cari pola ini, ganti jadi itu"
    #    r"<[^>]+>" artinya: cari semua yang diawali < dan diakhiri >
    text = re.sub(r"<[^>]+>", " ", text)

    # 2. Hapus URL (link website)
    text = re.sub(r"http\S+|www\S+", " ", text)

    # 3. Hapus karakter aneh (emoji, simbol, dll)
    #    Hanya simpan huruf, angka, spasi, dan tanda baca dasar
    text = re.sub(r"[^a-zA-Z0-9\s.,!?'-]", " ", text)

    # 4. Hapus spasi berlebih ("hello    world" → "hello world")
    text = re.sub(r"\s+", " ", text).strip()

    # 5. Ubah ke huruf kecil semua ("GREAT" → "great")
    text = text.lower()

    return text

def preprocess_dataframe(df):
    """
    Terapkan clean_text ke semua bari di tabel,
    juga hapus baris teks terlalu pendek(<10 karakter)

    """
    print("Membesihkan data....")
    
    # buat salinan
    df = df.copy()


    # terapkan fungsi clean_text setiap baris
    df["text_clean"] = df["text"].apply(clean_text)

    # hapus baris teksnya terlalu pendek
    before =len(df)
    df = df[df["text_clean"].str.len() > 10].reset_index(drop = True)
    after = len(df)

    if before != after:
        print(f"Hapus  {before - after} baris kosong /pendek")

    print(f"Data Bersih: {after} baris")
    return df

def split_data(df, config):
    """
     Bagi data jadi 3 bagian:
    - Train (70%) → untuk MELATIH model
    - Val (10%)   → untuk CEK performa selama training
    - Test (20%)  → untuk TES AKHIR (gak boleh disentuh sampai akhir
    """

    test_size = config["data"]["test_size"] # 0.2 20%
    val_size = config["data"]["val_size"]   # 0.1 10%
    seed = config["data"]["random_state"]   # 42 agar hasilnya konsisten


    # bagi pertama 80% train + val, 20% test
    train_val, test = train_test_split(
        df, 
        test_size= test_size,
        random_state= seed,
        stratify= df["label"] # pastikan proporsi positif/negatif seimbang
    )

    # bagi kedua dari 80% tadi ambil 10% val
    val_ratio = val_size / (1 - test_size) # 0.1 /0,8 = 0.125
    train, val = train_test_split(
        train_val,
        test_size=val_ratio,
        random_state= seed,
        stratify=train_val["label"]
    )

    print(f"Split data — Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    return train, val, test


def save_splits(train, val, test, config):
    """
    Simpan ketiga bagian data ke file csv terpisah

    """

    processed_path = config["data"]["processed_data_path"] # "data/preprocessed"
    ensure_dirs(processed_path)

    # simpan masing masing

    for name, df in[("train", train), ("val", val), ("test", test)]:
        path = Path(processed_path) / f"{name}.csv" 
        df.to_csv(path, index =False)

    print(f"Data tersimpan di {processed_path}/")

if __name__ == "__main__":
    config = load_config()                                          # 1. Baca config
    raw_path = Path(config["data"]["raw_data_path"]) / "imdb_raw.csv"
    print(f"Membaca data dari: {raw_path}")
    df = pd.read_csv(raw_path)                                     # 2. Baca CSV mentah
    df = preprocess_dataframe(df)                                   # 3. Bersihin teks
    train, val, test = split_data(df, config)                      # 4. Bagi 3
    save_splits(train, val, test, config)                           # 5. Simpan
    print("Selesai!")