import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency


def detect_numeric_drift(train_df, prod_df, num_features, alpha=0.05):

    drift_results = {}

    for col in num_features:
        stat, p_value = ks_2samp(train_df[col], prod_df[col])

        drift_results[col] = {
            "p_value": p_value,
            "drift": p_value < alpha
        }

    return drift_results


def detect_categorical_drift(train_df, prod_df, cat_features, alpha=0.05):

    drift_results = {}

    for col in cat_features:

        train_counts = train_df[col].value_counts(normalize=True)
        prod_counts = prod_df[col].value_counts(normalize=True)

        all_categories = set(train_counts.index).union(set(prod_counts.index))

        train_dist = [train_counts.get(cat, 0) for cat in all_categories]
        prod_dist = [prod_counts.get(cat, 0) for cat in all_categories]

        contingency_table = np.array([train_dist, prod_dist])

        _, p_value, _, _ = chi2_contingency(contingency_table)

        drift_results[col] = {
            "p_value": p_value,
            "drift": p_value < alpha
        }

    return drift_results


def summarize_drift(drift_dict):

    total = len(drift_dict)
    drifted = sum(1 for v in drift_dict.values() if v["drift"])

    return {
        "total_features": total,
        "drifted_features": drifted,
        "drift_ratio": drifted / total if total > 0 else 0
    }