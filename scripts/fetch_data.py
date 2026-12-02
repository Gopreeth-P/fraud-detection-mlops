"""Fetch the credit-card fraud dataset (OpenML id 1597) into data/creditcard.csv."""
import argparse
import os
import stat

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT_PATH = os.path.join(ROOT, "data", "creditcard.csv")
COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists")
    args = ap.parse_args()
    if args.force and os.path.exists(OUT_PATH):
        os.chmod(OUT_PATH, stat.S_IRUSR | stat.S_IWUSR)  # may be read-only
        os.remove(OUT_PATH)
    if os.path.exists(OUT_PATH):
        print(f"{OUT_PATH} already exists; nothing to do.")
        return

    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=1597, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    # OpenML may deliver Class as category with values like '0' or "'0'".
    df["Class"] = (
        df["Class"].astype(str).str.strip().str.strip("'\"").astype(int)
    )
    df = df[COLUMNS]
    assert len(df) == 284_807 and int(df["Class"].sum()) == 492, (
        f"unexpected dataset: {len(df)} rows, {int(df['Class'].sum())} frauds "
        "(expected 284,807 rows and 492 frauds)"
    )
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
