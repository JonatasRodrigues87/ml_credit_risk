import pandas as pd
import numpy as np


def simulate_numeric_drift(df, columns, intensity=0.3):
    """
    Aplica drift em variáveis numéricas
    """
    df_drifted = df.copy()

    for col in columns:
        shift = df[col].mean() * intensity
        noise = np.random.normal(0, df[col].std() * intensity, size=len(df))

        df_drifted[col] = df[col] + shift + noise

    return df_drifted


def simulate_categorical_drift(df, column, dominant_class=None, intensity=0.7):
    """
    Aumenta frequência de uma categoria
    """
    df_drifted = df.copy()

    if dominant_class is None:
        dominant_class = df[column].mode()[0]

    mask = np.random.rand(len(df)) < intensity
    df_drifted.loc[mask, column] = dominant_class

    return df_drifted


def simulate_feature_shift(df, column, factor=1.5):
    """
    Multiplica uma feature (ex: inflação simulada)
    """
    df_drifted = df.copy()
    df_drifted[column] = df[column] * factor

    return df_drifted


def simulate_full_drift(df, num_features, cat_features):

    df_drifted = df.copy()

    # =========================
    # Drift numérico
    # =========================
    df_drifted = simulate_numeric_drift(
        df_drifted,
        num_features,
        intensity=0.4
    )

    # =========================
    # Drift categórico
    # =========================
    if cat_features:
        df_drifted = simulate_categorical_drift(
            df_drifted,
            column=cat_features[0],
            intensity=0.6
        )

    # =========================
    # Drift específico (exemplo)
    # =========================
    if len(num_features) > 0:
        df_drifted = simulate_feature_shift(
            df_drifted,
            column=num_features[0],
            factor=1.8
        )

    return df_drifted