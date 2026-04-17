from sklearn.metrics import roc_auc_score, classification_report

def evaluate(model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)

    report = classification_report(y_test, y_pred)

    return {
        "roc_auc": roc_auc,
        "report": report
    }