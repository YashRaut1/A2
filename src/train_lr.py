import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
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
    "solver": "lbfgs",
    "max_iter": 1000,
    "random_state": 8888
}

with mlflow.start_run(run_name="Logistic Regression Iris"):
    lr = LogisticRegression(**params)
    lr.fit(X_train, y_train)

    y_pred = lr.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    mlflow.log_params(params)
    mlflow.log_metric("accuracy", acc)

    signature = infer_signature(X_train, lr.predict(X_train))

    mlflow.sklearn.log_model(
        lr,
        artifact_path="lr_model",
        signature=signature,
        input_example=X_train[:5]
    )

    os.makedirs("models", exist_ok=True)
    with open("models/lr_model.pkl", "wb") as f:
        pickle.dump(lr, f)
