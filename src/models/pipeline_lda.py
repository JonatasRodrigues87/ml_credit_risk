from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def build_pipeline_lda(preprocessor):

    return Pipeline([
        ("preprocessing", preprocessor),
        ("lda", LinearDiscriminantAnalysis()),
        ("model", XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42
        ))
    ])