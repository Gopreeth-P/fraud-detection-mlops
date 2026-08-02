import pandas as pd
import os
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier



SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "creditcard.csv")

df=pd.read_csv(DATA_PATH)
x = df.drop("Class", axis=1)
y=df["Class"].str.strip("'").astype(int)

print(df["Class"].unique()[:5])
print(df["Class"].dtype)


"""X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

model = XGBClassifier(
    n_estimators=100,      
    max_depth=4,           
    eval_metric="logloss", 
    random_state=42
)
model.fit(X_train, y_train)


from sklearn.metrics import classification_report

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=["Not Fraud", "Fraud"]))

import joblib

MODEL_DIR = os.path.join(SCRIPT_DIR, "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(model, os.path.join(MODEL_DIR, "fraud_model.pkl"))
print("Model saved to", os.path.join(MODEL_DIR, "fraud_model.pkl"))"""
