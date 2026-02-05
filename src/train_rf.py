import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from mlflow.models import infer_signature
import pickle
import os

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("MLFlow Quickstart")

# Load data from CSV
df = pd.read_csv("data/iris.csv")
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

params = {
    "n_estimators": 100,
    "max_depth": 5,
    "random_state": 8888
}

with mlflow.start_run(run_name="Random Forest Iris"):
    rf = RandomForestClassifier(**params)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    mlflow.log_params(params)
    mlflow.log_metric("accuracy", acc)

    signature = infer_signature(X_train, rf.predict(X_train))

    mlflow.sklearn.log_model(
        rf,
        artifact_path="rf_model",
        signature=signature,
        input_example=X_train[:5]
    )

    os.makedirs("models", exist_ok=True)
    with open("models/rf_model.pkl", "wb") as f:
        pickle.dump(rf, f)
