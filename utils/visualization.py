import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import pandas as pd
import numpy as np

def plot_price_distribution(df):
    """
    Creates a histogram showing the distribution of SalePrice.
    """
    fig = px.histogram(df, x='SalePrice', nbins=50, 
                       title='House Price Distribution',
                       color_discrete_sequence=['#636EFA'],
                       labels={'SalePrice': 'Price ($)'})
    fig.update_layout(template='plotly_white', margin=dict(t=50, l=10, r=10, b=10))
    return fig

def plot_feature_correlation(df, numerical_features):
    """
    Creates a heatmap for the correlation of numerical features.
    """
    # Select top 15 numerical features with highest correlation to SalePrice
    corr_matrix = df[numerical_features + ['SalePrice']].corr()
    top_corr_features = corr_matrix['SalePrice'].sort_values(ascending=False).index[:15]
    top_corr_matrix = df[top_corr_features].corr()
    
    fig = px.imshow(top_corr_matrix, 
                    text_auto=".2f", 
                    color_continuous_scale='RdBu_r',
                    title='Top 15 Feature Correlations (with Price)')
    fig.update_layout(template='plotly_white', margin=dict(t=50, l=10, r=10, b=10))
    return fig

def plot_price_vs_quality(df):
    """
    Creates a boxplot of SalePrice vs Overall Quality.
    """
    fig = px.box(df, x='OverallQual', y='SalePrice', 
                 title='Sale Price distribution by Overall Quality',
                 color='OverallQual',
                 labels={'OverallQual': 'Quality (1-10)', 'SalePrice': 'Price ($)'})
    fig.update_layout(template='plotly_white', margin=dict(t=50, l=10, r=10, b=10))
    return fig

def plot_model_comparison(results):
    """
    Creates a bar chart comparing model performance metrics (R2, RMSE, MAE).
    """
    models = list(results.keys())
    r2_scores = [results[m]['R2'] for m in models]
    
    fig = px.bar(x=models, y=r2_scores, 
                 labels={'x': 'Model', 'y': 'R² Score'},
                 title='Model Performance Comparison (R²)',
                 color=r2_scores,
                 color_continuous_scale='Viridis')
    fig.update_layout(template='plotly_white', showlegend=False, margin=dict(t=50, l=10, r=10, b=10))
    return fig

def plot_feature_importance(importance_df):
    """
    Creates a bar chart for feature importance.
    """
    if importance_df is None:
        return None
    
    # Take top 15
    top_15 = importance_df.head(15).iloc[::-1] # Reverse for plot
    
    fig = px.bar(top_15, x='Importance', y='Feature', 
                 orientation='h',
                 title='Top 15 Most Important Features',
                 color='Importance',
                 color_continuous_scale='Blues')
    fig.update_layout(template='plotly_white', showlegend=False, margin=dict(t=50, l=10, r=10, b=10))
    return fig
