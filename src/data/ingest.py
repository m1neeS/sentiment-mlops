# import data
import pandas as pd
from datasets import load_dataset
from pathlib import Path
from src.utils.helpers import load_config, ensure_dirs


def download_data(config):
    """
    Donwload dataset IMDB dari Hugging Face
    IMDB = 50.000 review film yang sudah dilabeli positif/negatif

    """
    print("Downloding IMDB Dataset.....")

    # download dari internet
    dataset = load_dataset("imdb")

    # dataset punya 2 bagian: train dan test
    # gabung kan
    train_df = dataset["train"].to_pandas() # 25.000 data training -> ubah ke pandas
    test_df = dataset["test"].to_pandas() # 25.000 data test -> ubah ke panda 
    full_df = pd.concat([train_df, test_df], ignore_index= True) # jadi 50.000 data

    # ambil 5000 agar training cepat
    subset_size = config["data"]["subset_size"]
    full_df = full_df.sample(
        n = subset_size,     # ambil 5000 data secara acak
        random_state = config["data"]["random_state"] # random state 42 agar hasilnya selalu sama
    )

    print(f"Dataset siap: {len(full_df)} rows")

    return full_df 

def save_raw_data(df, config):
    """
    Simpan data mentah ke csv
    agar tidak perlu download ulang lagi
    """

    # ambil path folder dari config
    raw_path = config["data"]["raw_data_path"]

    #bikin folder jika belum ada
    ensure_dirs(raw_path)

    #simpan ke csv
    output_path = Path(raw_path) / "imdb_raw.csv"  # data/raw/imdb_raw.csv
    df.to_csv(output_path, index = False) # arti index false (jangan simpan no baris)

    print(f"Data tersimpan di  {output_path}")

    return str(output_path)


if __name__ == "__main__":
    config = load_config()          # baca pengaturan config.yaml
    df = download_data(config)      # donwload data dari internet
    save_raw_data(df, config)       # simpan ke file csv
    print("Selesai! ")