import pandas as pd
import os
from evidently import Report
from evidently.presets import DataDriftPreset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "creditcard.csv")

df = pd.read_csv(DATA_PATH)

df = df.drop("Class", axis=1)
midpoint = df["Time"].median()
reference_data = df[df["Time"] <= midpoint]
current_data = df[df["Time"] > midpoint]

print("Reference data size:", reference_data.shape[0])
print("Current data size:", current_data.shape[0])

report = Report(metrics=[DataDriftPreset()])
result = report.run(reference_data=reference_data, current_data=current_data)

report_path = os.path.join(SCRIPT_DIR, "..", "drift_report.html")
result.save_html(report_path)
print("Drift report saved to", report_path)