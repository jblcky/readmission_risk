from xgboost import XGBClassifier

def train_xgboost(
    X_train, y_train,
    X_val=None, y_val=None,
    n_estimators=250,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=1,
    early_stopping_rounds=20
):
    # -----------------------------
    # Collect model parameters
    # -----------------------------
    model_params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "random_state": random_state,
        "n_jobs": n_jobs,
        "eval_metric": "logloss"
    }

    model = XGBClassifier(
        **model_params
    )

    if X_val is not None and y_val is not None:
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=early_stopping_rounds,
            verbose=False
        )
    else:
        model.fit(X_train, y_train)

    return model, model_params
