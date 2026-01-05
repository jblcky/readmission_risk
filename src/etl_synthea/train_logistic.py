# src/models/train_logistic.py
from sklearn.linear_model import LogisticRegression
import mlflow

def train_logistic(
    X_train,
    y_train,
    solver: str = "liblinear",
    max_iter: int = 200,
    class_weight: str = "balanced",
    random_state: int = 42
):
    # log into mlflow logistic parameters
    logistic_params = {
    "solver": "liblinear",
    "max_iter": 200,
    "class_weight": "balanced",
    "random_state": 42
    }

    mlflow.log_params(logistic_params)

    model = LogisticRegression(
        solver=solver,
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_state
    )
    model.fit(X_train, y_train)
    return model
