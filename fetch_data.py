from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

output = DATA_DIR / "credit_default.csv"

if not output.exists():
    dataset = fetch_ucirepo(id=350)
    df = dataset.data.features.copy()
    df["DEFAULT"] = dataset.data.targets.iloc[:, 0].values
    df.to_csv(output, index=False)

df = pd.read_csv(output)
print("Dataset:", df.shape)
print("Columns:", df.columns.tolist())
print("Target distribution:")
print(df["DEFAULT"].value_counts())
