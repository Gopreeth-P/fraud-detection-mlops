import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
import joblib
import mlflow
import mlflow.xgboost

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "creditcard.csv")
mlflow.set_tracking_uri(f"sqlite:///{os.path.join(SCRIPT_DIR, '..', 'mlflow.db')}")
mlflow.set_experiment("fraud-detection")

df = pd.read_csv(DATA_PATH)
X = df.drop("Class", axis=1)
y = df["Class"].str.strip("'").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

n_estimators =1000
max_depth = 100

with mlflow.start_run():
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        eval_metric="logloss",
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=["Not Fraud", "Fraud"]))

    mlflow.log_metric("precision_fraud", precision_score(y_test, y_pred))
    mlflow.log_metric("recall_fraud", recall_score(y_test, y_pred))
    mlflow.log_metric("f1_fraud", f1_score(y_test, y_pred))

    mlflow.xgboost.log_model(model, "model")

    MODEL_DIR = os.path.join(SCRIPT_DIR, "..", "models")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODEL_DIR, "fraud_model.pkl"))
    print("Model saved to", os.path.join(MODEL_DIR, "fraud_model.pkl"))