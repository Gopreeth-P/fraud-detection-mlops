"""Data loading and the time-ordered split, shared by training and replay."""
import pandas as pd

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Class"] = df["Class"].astype(str).str.strip().str.strip("'\"").astype(int)
    return df.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """60/20/20 by position; df must already be sorted by Time."""
    n = len(df)
    i1, i2 = int(n * 0.6), int(n * 0.8)
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
