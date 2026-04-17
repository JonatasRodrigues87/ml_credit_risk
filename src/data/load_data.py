import pandas as pd
from src.utils.config import DATA_PATH

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)

    # remover colunas irrelevantes do Kaggle
    df.columns = df.columns.str.strip().str.lower()

    # Aplicar strip apenas nas colunas de texto
    return df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)

    