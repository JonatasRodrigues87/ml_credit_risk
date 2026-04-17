from src.data.load_data import load_data
from src.data.validation import validate_data
from src.data.cleaning import clean_data

from src.models.pipeline import build_pipeline
from src.models.train import train_model

from src.utils.config import TARGET, NUM_FEATURES, CAT_FEATURES

from src.monitoring.run_monitoring import run_monitoring



def main():

    print("Carregando dados...")
    df = load_data()

    print("Validando dados...")
    validate_data(df)

    print("Limpando dados...")
    df = clean_data(df)

    print("Separando X e y...")
    X = df.drop(TARGET, axis=1)
    y = df[TARGET]

    print("Construindo pipeline...")
    pipeline = build_pipeline(
        num_features=NUM_FEATURES, cat_features=CAT_FEATURES
    )

    print("Treinando modelo...")
    model, encoder = train_model(pipeline, X, y)

    print("Treinamento finalizado com sucesso!")

    # carregar dados de produção (exemplo)
    prod_df = load_data("data/processed/new_data.csv")

    results = run_monitoring(model, df, prod_df)

    print(results)


if __name__ == "__main__":
    main()