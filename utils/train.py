import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
import joblib
import os
from utils.data_processing import load_raw_data, get_preprocessor

def train_models():
    # Load data
    df = load_raw_data()
    
    # Drop Id and rows where SalePrice is missing
    df = df.drop('Id', axis=1)
    df = df.dropna(subset=['SalePrice'])
    
    X = df.drop('SalePrice', axis=1)
    y = df['SalePrice']
    
    # Identify numerical and categorical features
    numerical_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Handle MSSubClass as categorical
    if 'MSSubClass' in numerical_features:
        numerical_features.remove('MSSubClass')
        categorical_features.append('MSSubClass')
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define models
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(random_state=42),
        'XGBoost': XGBRegressor(random_state=42)
    }
    
    # Hyperparameter tuning for Random Forest (simplified for speed)
    param_grids = {
        'Linear Regression': {},
        'Random Forest': {
            'model__n_estimators': [100, 200],
            'model__max_depth': [None, 10, 20]
        },
        'XGBoost': {
            'model__n_estimators': [100, 200],
            'model__learning_rate': [0.01, 0.1]
        }
    }
    
    results = {}
    best_overall_model = None
    best_overall_score = float('-inf')
    best_overall_pipeline = None

    preprocessor = get_preprocessor(numerical_features, categorical_features)

    for name, model in models.items():
        print(f"Training {name}...")
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ])
        
        grid_search = GridSearchCV(pipeline, param_grids[name], cv=3, scoring='r2', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'Best Estimator': best_model,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'Best Params': grid_search.best_params_
        }
        
        print(f"{name} - R2: {r2:.4f}, RMSE: {rmse:.4f}")
        
        if r2 > best_overall_score:
            best_overall_score = r2
            best_overall_model = name
            best_overall_pipeline = best_model

    # Save best model
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_overall_pipeline, 'models/best_model.pkl')
    
    # Save training results for dashboard
    joblib.dump(results, 'models/training_results.pkl')
    
    # Save feature names for reference
    feature_info = {
        'numerical': numerical_features,
        'categorical': categorical_features,
        'target': 'SalePrice'
    }
    joblib.dump(feature_info, 'models/feature_info.pkl')
    
    print(f"\nBest Model: {best_overall_model} with R2: {best_overall_score:.4f}")
    return results

if __name__ == "__main__":
    train_models()
