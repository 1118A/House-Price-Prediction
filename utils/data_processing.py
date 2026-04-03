import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
import os
import joblib

def load_raw_data(save_path='data/house_prices.csv'):
    """
    Fetch the Ames Housing dataset from OpenML and save it locally.
    """
    if os.path.exists(save_path):
        return pd.read_csv(save_path)
    
    print("Fetching Ames Housing dataset from OpenML...")
    housing = fetch_openml(name="house_prices", as_frame=True, version=1)
    df = housing.frame
    
    # Ensure data directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    return df

def get_preprocessor(numerical_features, categorical_features):
    """
    Create a scikit-learn preprocessor pipeline using ColumnTransformer.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder

    # Numeric Pipeline: Impute missing values with median, then scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical Pipeline: Impute missing with most frequent, then one-hot encode
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    return preprocessor

if __name__ == "__main__":
    # Test data loading
    df = load_raw_data()
    print(f"Dataset loaded with shape: {df.shape}")
    print(f"Features: {df.columns.tolist()[:10]}...")
