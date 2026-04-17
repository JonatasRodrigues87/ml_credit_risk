from sklearn.metrics import roc_auc_score, accuracy_score


def evaluate_model_drift(model, X, y):

    y_proba = model.predict_proba(X)[:, 1]
    y_pred = model.predict(X)

    metrics = {
        "roc_auc": roc_auc_score(y, y_proba),
        "accuracy": accuracy_score(y, y_pred)
    }

    return metrics