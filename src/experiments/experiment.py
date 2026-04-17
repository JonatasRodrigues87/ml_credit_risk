import mlflow
import mlflow.sklearn
import time

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


def run_experiment(name, pipeline, X, y):

    with mlflow.start_run(run_name=name):

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            stratify=y,
            test_size=0.2,
            random_state=42
        )

        # Tempo de treino
        start_time = time.time()

        pipeline.fit(X_train, y_train)

        train_time = time.time() - start_time

        # Predição
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_proba)

        # =========================
        # LOGGING
        # =========================
        mlflow.log_param("model_name", name)

        if "pca" in pipeline.named_steps:
            mlflow.log_param("dim_reduction", "PCA")
        elif "lda" in pipeline.named_steps:
            mlflow.log_param("dim_reduction", "LDA")
        else:
            mlflow.log_param("dim_reduction", "None")

        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.log_metric("train_time", train_time)

        mlflow.sklearn.log_model(pipeline, "model")

        print(f"{name} → ROC AUC: {roc_auc:.4f} | Tempo: {train_time:.2f}s")