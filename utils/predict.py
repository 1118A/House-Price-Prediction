import joblib
import pandas as pd
import numpy as np

def load_model(model_path='models/best_model.pkl'):
    return joblib.load(model_path)

def predict_price(input_data, model_path='models/best_model.pkl'):
    """
    Predict house price based on input data (dict or DataFrame).
    """
    model = load_model(model_path)
    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])
    
    # Ensure all columns are present (model pipeline handles preprocessing)
    prediction = model.predict(input_data)
    return prediction[0]

def get_feature_importance():
    """
    Extract feature importance from the best model if available.
    """
    try:
        model_pipeline = load_model()
        model = model_pipeline.named_steps['model']
        
        # Check if model has feature_importances_
        if hasattr(model, 'feature_importances_'):
            # Get feature names after preprocessing
            preprocessor = model_pipeline.named_steps['preprocessor']
            # This is tricky because OneHotEncoder adds columns
            # We can get them from the transformers
            feature_names = []
            for name, transformer, columns in preprocessor.transformers_:
                if name == 'cat':
                    # Get names from OneHotEncoder
                    ohe = transformer.named_steps['onehot']
                    cat_features = ohe.get_feature_names_out(columns)
                    feature_names.extend(cat_features)
                elif name == 'num':
                    feature_names.extend(columns)
            
            importances = model.feature_importances_
            feature_imp_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values(by='Importance', ascending=False)
            
            return feature_imp_df
    except Exception as e:
        print(f"Error getting feature importance: {e}")
    return None

if __name__ == "__main__":
    # Example prediction (using a row from training data if exists)
    try:
        from utils.data_processing import load_raw_data
        df = load_raw_data()
        sample = df.iloc[0:1].drop(['Id', 'SalePrice'], axis=1)
        price = predict_price(sample)
        print(f"Sample Prediction: ${price:,.2f}")
    except Exception as e:
        print(f"Test prediction failed: {e}")
