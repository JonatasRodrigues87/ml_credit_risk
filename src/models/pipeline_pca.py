from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from xgboost import XGBClassifier


def build_pipeline_pca(preprocessor):

    return Pipeline([
        ("preprocessing", preprocessor),
        ("pca", PCA(n_components=0.95)),  # mantém 95% da variância
        ("model", XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42
        ))
    ])