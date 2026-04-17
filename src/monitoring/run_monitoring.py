import mlflow
import pandas as pd
from datetime import datetime

from src.monitoring.drift import (
    detect_numeric_drift,
    detect_categorical_drift,
    summarize_drift
)

from src.monitoring.model_monitor import evaluate_model_drift
from src.monitoring.simulate_drift import simulate_full_drift

from src.data.load_data import load_data
from src.data.validation import validate_data
from src.data.cleaning import clean_data
from src.models.pipeline import build_pipeline
from src.utils.config import NUM_FEATURES, CAT_FEATURES, TARGET


def run_monitoring(
    model,
    train_df: pd.DataFrame,
    prod_df: pd.DataFrame = None,
    simulate_drift: bool = False
):
    """
    Executa monitoramento completo:
    - Data Drift
    - Model Drift
    - Logging no MLflow
    """

    print("\nIniciando monitoramento...\n")

    # =========================
    # Gerar dados de produção
    # =========================
    if prod_df is None:
        prod_df = load_data()
        print("Validando dados...")
        validate_data(prod_df)

        print("Limpando dados...")
        prod_df = clean_data(prod_df)

    # =========================
    # Simular drift (opcional)
    # =========================
    if simulate_drift:
        print("Simulando drift nos dados de produção...\n")
        prod_df = simulate_full_drift(
            prod_df,
            num_features=NUM_FEATURES,
            cat_features=CAT_FEATURES
        )

    # =========================
    # Separar target
    # =========================
    y_prod = prod_df[TARGET].map({
        "Approved": 0,
        "Rejected": 1
    }).astype(int)

    X_prod = prod_df.drop(TARGET, axis=1)

    # =========================
    # DATA DRIFT
    # =========================
    print("Detectando data drift...")

    num_drift = detect_numeric_drift(
        train_df,
        prod_df,
        NUM_FEATURES
    )

    cat_drift = detect_categorical_drift(
        train_df,
        prod_df,
        CAT_FEATURES
    )

    num_summary = summarize_drift(num_drift)
    cat_summary = summarize_drift(cat_drift)

    print(f"Num drift ratio: {num_summary['drift_ratio']:.2f}")
    print(f"Cat drift ratio: {cat_summary['drift_ratio']:.2f}")

    # =========================
    # MODEL DRIFT
    # =========================
    print("\nAvaliando model drift...")

    model_metrics = evaluate_model_drift(
        model,
        X_prod,
        y_prod
    )

    print(f"ROC AUC produção: {model_metrics['roc_auc']:.4f}")
    print(f"Accuracy produção: {model_metrics['accuracy']:.4f}")

    # =========================
    # MLflow Logging
    # =========================
    print("\nRegistrando no MLflow...")

    mlflow.set_experiment("model-monitoring")

    with mlflow.start_run(run_name=f"monitoring_{datetime.now()}"):

        mlflow.log_metric("num_drift_ratio", num_summary["drift_ratio"])
        mlflow.log_metric("cat_drift_ratio", cat_summary["drift_ratio"])

        mlflow.log_metric("roc_auc_prod", model_metrics["roc_auc"])
        mlflow.log_metric("accuracy_prod", model_metrics["accuracy"])

        mlflow.log_param("n_num_features", len(NUM_FEATURES))
        mlflow.log_param("n_cat_features", len(CAT_FEATURES))
        mlflow.log_param("simulate_drift", simulate_drift)

    # =========================
    # ALERTAS
    # =========================
    print("\nVerificando alertas...\n")

    alerts = []

    if num_summary["drift_ratio"] > 0.3:
        alerts.append("Alto drift numérico")

    if cat_summary["drift_ratio"] > 0.3:
        alerts.append("Alto drift categórico")

    if model_metrics["roc_auc"] < 0.90:
        alerts.append("Queda de performance do modelo")

    if alerts:
        print("ALERTAS DETECTADOS:")
        for alert in alerts:
            print(f"- {alert}")
    else:
        print("Sistema estável")

    results = {
        "data_drift": {
            "numeric": num_summary,
            "categorical": cat_summary
        },
        "model_metrics": model_metrics,
        "alerts": alerts
    }

    print("\nResultado final:")
    print(results)

    return results


# =========================
# MAIN
# =========================
if __name__ == "__main__":

    print("\nExecutando pipeline de monitoramento...\n")

    # =========================
    # Carregar dados
    # =========================
    df = load_data()

    print("Validando dados...")
    validate_data(df)

    print("Limpando dados...")
    df = clean_data(df)

    y = df[TARGET].map({
        "Approved": 0,
        "Rejected": 1
    }).astype(int)

    X = df.drop(TARGET, axis=1)
    
    # =========================
    # Treinar modelo
    # =========================
    print("Treinando modelo baseline...\n")

    pipeline = build_pipeline(NUM_FEATURES, CAT_FEATURES)
    pipeline.fit(X, y)

    # =========================
    # Rodar monitoramento
    # =========================
    results = run_monitoring(
        model=pipeline,
        train_df=df,
        simulate_drift=True  # ativa simulação de drift
    )

    print("\n Monitoramento concluído.")