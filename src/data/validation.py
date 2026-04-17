def validate_data(df):

    if df.empty:
        raise ValueError("Dataset vazio")

    if df.isnull().mean().mean() > 0.5:
        raise ValueError("Dataset com muitos nulos")

    return True