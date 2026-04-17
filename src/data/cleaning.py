def clean_data(df):

    df = df.drop_duplicates()

    # remover colunas loan_id e self_employed, pois não influenciam no resultado
    return df.drop(columns=['loan_id','self_employed'])