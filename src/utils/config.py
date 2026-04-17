DATA_PATH = "data/raw/loan_approval_dataset.csv"

TARGET = "loan_status"

NUM_FEATURES = [
                'no_of_dependents', 
                'income_annum', 
                'loan_amount', 
                'loan_term', 
                'cibil_score', 
                'residential_assets_value',
                'commercial_assets_value', 
                'luxury_assets_value', 
                'bank_asset_value'
                ]           

CAT_FEATURES = ["education"]