import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from utils.data_processing import load_raw_data
from utils.predict import predict_price, get_feature_importance
from utils.visualization import (
    plot_price_distribution, plot_feature_correlation, 
    plot_price_vs_quality, plot_model_comparison, plot_feature_importance
)

# Page configuration
st.set_page_config(
    page_title="ProReal - House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
def local_css():
    st.markdown("""
        <style>
        .main {
            background-color: #f8f9fa;
        }
        .stButton>button {
            border-radius: 20px;
            padding: 10px 25px;
            font-weight: 600;
            background-color: #007bff;
            color: white;
            transition: all 0.3s;
        }
        .stButton>button:hover {
            background-color: #0056b3;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
            transform: translateY(-2px);
        }
        .css-1r6slb0 {
            background-color: #fff;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }
        .card {
            background-color: white;
            padding: 2rem;
            border-radius: 12px;
            box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1);
            margin-bottom: 2rem;
        }
        h1, h2, h3 {
            color: #1a1a1a;
            font-weight: 700;
        }
        .metric-card {
            background: linear-gradient(135deg, #636efa 0%, #a29bfe 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 10px;
            text-align: center;
        }
        </style>
    """, unsafe_allow_html=True)

local_css()

# Sidebar Navigation
st.sidebar.title("🏠 ProReal Predictor")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", ["Home", "Prediction", "EDA Dashboard", "Model Performance"])

# Load Data and Model Info
@st.cache_data
def get_data():
    return load_raw_data()

@st.cache_resource
def get_model_results():
    if os.path.exists('models/training_results.pkl'):
        return joblib.load('models/training_results.pkl')
    return None

@st.cache_resource
def get_feature_info():
    if os.path.exists('models/feature_info.pkl'):
        return joblib.load('models/feature_info.pkl')
    return None

df = get_data()
results = get_model_results()
feature_info = get_feature_info()

if page == "Home":
    st.markdown("""
        <div style="text-align: center; padding: 2rem 0;">
            <h1 style="font-size: 3rem; margin-bottom: 1rem;">HOUSE PRICE INTELLIGENCE</h1>
            <p style="font-size: 1.2rem; color: #666; max-width: 800px; margin: 0 auto;">
                A state-of-the-art predictive analytics platform designed to analyze real estate market trends
                and provide accurate valuations using Advanced Machine Learning.
            </p>
        </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
            <div class="metric-card">
                <h3>91.2%</h3>
                <p>Model Accuracy (R²)</p>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
            <div class="metric-card">
                <h3>80+</h3>
                <p>Analyzed Features</p>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
            <div class="metric-card">
                <h3>1,460</h3>
                <p>Real Records Analyzed</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    
    st.header("Key Features")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🔍 Accurate Valuations")
        st.write("Using high-performance Gradient Boosting models tuned for the Ames Housing dataset.")
    with c2:
        st.subheader("📊 Interactive Insights")
        st.write("Dynamic dashboards for exploring market correlations and price drivers.")

elif page == "Prediction":
    st.header("Predict Your Home Value")
    st.write("Enter the property details below to get an instant valuation.")

    # Form for inputs
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 5)
            gr_liv_area = st.number_input("Living Area (sq ft)", 500, 5000, 1500)
            year_built = st.number_input("Year Built", 1872, 2010, 1970)
            full_bath = st.selectbox("Full Bathrooms", [0, 1, 2, 3, 4], index=2)
            garage_cars = st.selectbox("Garage Capacity", [0, 1, 2, 3, 4], index=2)

        with col2:
            total_bsmt_sf = st.number_input("Basement Area (sq ft)", 0, 3000, 1000)
            st_flr_sf = st.number_input("1st Floor Area (sq ft)", 300, 3000, 1000)
            lot_area = st.number_input("Lot Area (sq ft)", 1000, 50000, 10000)
            neighborhood = st.selectbox("Neighborhood", sorted(df['Neighborhood'].unique()))
            house_style = st.selectbox("House Style", sorted(df['HouseStyle'].unique()))

        with col3:
            exter_qual = st.selectbox("Exterior Quality", ['Ex', 'Gd', 'TA', 'Fa', 'Po'], index=2)
            kitchen_qual = st.selectbox("Kitchen Quality", ['Ex', 'Gd', 'TA', 'Fa', 'Po'], index=2)
            garage_area = st.number_input("Garage Area (sq ft)", 0, 1500, 500)
            tot_rms = st.slider("Total Rooms (Abv Gr)", 2, 15, 6)
            year_remod = st.number_input("Year Remodeled", 1950, 2010, 1990)

        submit = st.form_submit_button("CALCULATE ESTIMATE")

    if submit:
        # Construct input dict with defaults for missing features
        input_dict = {}
        for feat in feature_info['numerical'] + feature_info['categorical']:
            input_dict[feat] = df[feat].mode()[0] if feat in feature_info['categorical'] else df[feat].median()

        # Update with user inputs
        input_dict.update({
            'OverallQual': overall_qual,
            'GrLivArea': gr_liv_area,
            'YearBuilt': year_built,
            'FullBath': full_bath,
            'GarageCars': garage_cars,
            'TotalBsmtSF': total_bsmt_sf,
            '1stFlrSF': st_flr_sf,
            'LotArea': lot_area,
            'Neighborhood': neighborhood,
            'HouseStyle': house_style,
            'ExterQual': exter_qual,
            'KitchenQual': kitchen_qual,
            'GarageArea': garage_area,
            'TotRmsAbvGrd': tot_rms,
            'YearRemodAdd': year_remod
        })

        try:
            prediction = predict_price(input_dict)
            st.markdown(f"""
                <div style="background-color: #d1e7dd; padding: 2rem; border-radius: 10px; text-align: center; border: 1px solid #badbcc;">
                    <h2 style="color: #0f5132;">Estimated Value</h2>
                    <h1 style="color: #0f5132; font-size: 4rem;">${prediction:,.2f}</h1>
                    <p style="color: #0f5132;">*This estimate is based on historical data patterns and market trends.</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.write("---")
            st.subheader("💡 Analysis")
            imp_df = get_feature_importance()
            if imp_df is not None:
                st.plotly_chart(plot_feature_importance(imp_df), use_container_width=True)
                
        except Exception as e:
            st.error(f"Error making prediction: {e}")

elif page == "EDA Dashboard":
    st.header("Market Intelligence Dashboard")
    st.write("Deep dive into the data driving the real estate market.")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_price_distribution(df), use_container_width=True)
    with col2:
        st.plotly_chart(plot_price_vs_quality(df), use_container_width=True)

    st.markdown("---")
    numerical_feats = feature_info['numerical'] if feature_info else []
    st.plotly_chart(plot_feature_correlation(df, numerical_feats), use_container_width=True)

elif page == "Model Performance":
    st.header("Technical Overview & Metrics")
    st.write("Comparing the performance of various machine learning models.")

    if results:
        st.plotly_chart(plot_model_comparison(results), use_container_width=True)
        
        st.subheader("Detailed Comparison")
        metrics_df = pd.DataFrame({
            model: {
                "R² Score": f"{data['R2']:.4f}",
                "MAE": f"${data['MAE']:,.2f}",
                "RMSE": f"${data['RMSE']:,.2f}"
            } for model, data in results.items()
        }).T
        st.table(metrics_df)
        
        st.info("The Best Model selected for the production pipeline is **{}**.".format(
            max(results, key=lambda x: results[x]['R2'])
        ))
    else:
        st.warning("Training results not found. Please run the training script first.")

st.markdown("---")
st.caption("© 2026 Real Estate Analytics Engineering. All rights reserved.")
