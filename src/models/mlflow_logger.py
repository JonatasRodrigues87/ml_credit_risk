import mlflow
import mlflow.sklearn


def start_experiment(name="credit-risk"):
    mlflow.set_experiment(name)
    return mlflow.start_run()


def log_params(params):
    mlflow.log_params(params)


def log_metrics(metrics: dict):
    for k, v in metrics.items():
        if isinstance(v, (int, float)):
            mlflow.log_metric(k, v)


def log_model(model):
    mlflow.sklearn.log_model(model, "model")


def log_artifact(path):
    mlflow.log_artifact(path)