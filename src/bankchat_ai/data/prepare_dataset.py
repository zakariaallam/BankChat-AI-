from datasets import load_dataset
import pandas as pd
from pathlib import Path
from bankchat_ai.config import DATA_PATH



def load_data(dataset_id: str, cache_data: bool) -> pd.DataFrame:
    target_file = DATA_PATH / "raw" / "bitext.csv"

    if target_file.is_file():
        return pd.read_csv(target_file)

    csv_files = [f for f in DATA_PATH.rglob("*.csv") if f.is_file()]
    if csv_files:
        return pd.read_csv(csv_files[0])

    df = load_dataset(dataset_id)["train"].to_pandas()
    if cache_data:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target_file, index=False)
    return df
