import optuna
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.base import clone
from sklearn.metrics import make_scorer, roc_auc_score


def objective(trial, pipeline, X, y):

    local_pipeline = clone(pipeline)

    params = {
        "model__n_estimators": trial.suggest_int("n_estimators", 100, 400),
        "model__max_depth": trial.suggest_int("max_depth", 3, 10),
        "model__learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
    }

    local_pipeline.set_params(**params)

    scorer = make_scorer(
                roc_auc_score,
                response_method="predict_proba"
             )
    
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    score = cross_val_score(
        local_pipeline,
        X,
        y,
        cv=cv,
        scoring=scorer,
        n_jobs=-1,
        error_score="raise" 
    ).mean()

    return score


def tune_model(pipeline, X, y, n_trials=20):
   
    study = optuna.create_study(direction="maximize")

    study.optimize(
        lambda trial: objective(trial, pipeline, X, y),
        n_trials=n_trials,
        catch=(Exception,)
    )

    best_params = {f"model__{k}": v for k, v in study.best_params.items()}

    return best_params, study