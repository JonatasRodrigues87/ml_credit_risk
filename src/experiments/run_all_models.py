import mlflow

from src.models.pipeline import build_pipeline
from src.models.pipeline_pca import build_pipeline_pca
from src.models.pipeline_lda import build_pipeline_lda

from src.experiments.experiment import run_experiment

from src.data.load_data import load_data
from src.utils.config import TARGET, NUM_FEATURES, CAT_FEATURES


def main():

    mlflow.set_experiment("dimensionality-reduction-comparison")

    df = load_data()

    X = df.drop(TARGET, axis=1)
    y = df[TARGET]

    # Converter target
    y = y.map({
        "Approved": 0,
        "Rejected": 1
    }).astype(int)

    # Base preprocessing
    base_pipeline = build_pipeline(NUM_FEATURES, CAT_FEATURES)
    preprocessor = base_pipeline.named_steps["preprocessing"]

    # Modelos
    pipelines = {
        "baseline": build_pipeline(NUM_FEATURES, CAT_FEATURES),
        "pca": build_pipeline_pca(preprocessor),
        "lda": build_pipeline_lda(preprocessor),
    }

    # Rodar todos
    for name, pipeline in pipelines.items():
        run_experiment(name, pipeline, X, y)


if __name__ == "__main__":
    main()