from sklearn.preprocessing import LabelEncoder
import joblib

from src.models.split import split_data
from src.models.tuning import tune_model
from src.models.evaluate import evaluate
from src.models.mlflow_logger import *


def train_model(pipeline, X, y):

    # =========================
    # Encoding target
    # =========================
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # =========================
    # Split
    # =========================
    X_train, X_test, y_train, y_test = split_data(X, y_encoded)

    # =========================
    # MLflow start
    # =========================
    with start_experiment("xgboost-modular"):

        # =========================
        # Tuning
        # =========================
        best_params, study = tune_model(pipeline, X_train, y_train)

        pipeline.set_params(**best_params)

        # =========================
        # Train final
        # =========================
        pipeline.fit(X_train, y_train)

        # =========================
        # Evaluate
        # =========================
        results = evaluate(pipeline, X_test, y_test)

        # =========================
        # Logging
        # =========================
        log_params(study.best_params)

        log_metrics({
            "roc_auc": results["roc_auc"],
            "cv_best_score": study.best_value,
            "n_trials": len(study.trials)
        })

        log_model(pipeline)

        # salvar encoder
        joblib.dump(le, "label_encoder.pkl")
        log_artifact("label_encoder.pkl")

        # salvar relatório
        with open("report.txt", "w") as f:
            f.write(results["report"])

        log_artifact("report.txt")

        print(results["report"])
        print(f"ROC AUC: {results['roc_auc']:.4f}")

    return pipeline, le