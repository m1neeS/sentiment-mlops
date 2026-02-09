import yaml
from pathlib import Path

# fungsi meload config
def load_config(config_path="config/config.yaml"):
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Config tidak ditemukan : {config_path}")
    
    with open(path, "r") as f:
        config =yaml.safe_load(f)

    return config


def ensure_dirs(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok= True)
        