# Advanced House Price Prediction System

A high-performance Machine Learning solution for residential real estate valuation in Ames, Iowa. This project features a robust end-to-end ML pipeline, comprehensive EDA dashboards, and a professional-grade Streamlit application.

## 🚀 Features

- **End-to-End ML Pipeline**: Seamlessly handles data cleaning, imputation, encoding, and scaling.
- **Modern UI/UX**: Professional Streamlit dashboard with a premium dark/light-compatible interface.
- **Multiple Models**: Comparative analysis between Linear Regression, Random Forest, and XGBoost.
- **Explainable AI**: Integrated feature importance visualization to understand the drivers behind every valuation.
- **Containerized**: Fully Docker-ready for consistent cross-platform deployment.

## 📁 Repository Structure

```tree
.
├── data/               # Local dataset storage (CSV)
├── models/             # Serialized best-performing model pipelines (.pkl)
├── utils/              
│   ├── data_processing.py # Preprocessing & fetching logic
│   ├── train.py           # Training, tuning & model selection
│   ├── predict.py         # Prediction & feature importance utility
│   └── visualization.py   # Plotly-based interactive charts
├── app.py              # Main Streamlit web application
├── Dockerfile          # Production container configuration
├── requirements.txt    # Project dependencies
└── README.md           # Documentation
```

## 🛠️ Installation & Setup

### Local Prerequisites
- Python 3.9+
- `pip` package manager

### 1. Clone & Setup
```bash
git clone <your-repo-url>
cd house-price-predictor
pip install -r requirements.txt
```

### 2. Run Data Pipeline & Training
```bash
# This will fetch the dataset and train models
python utils/train.py
```

### 3. Launch the Application
```bash
streamlit run app.py
```

## 🐳 Docker Deployment

### Build the image
```bash
docker build -t house-price-predictor .
```

### Run the container
```bash
docker run -p 8501:8501 house-price-predictor
```
The app will be accessible at `http://localhost:8501`.

## 📊 Model Performance

| Model | R² Score | RMSE | MAE |
|-------|----------|------|-----|
| XGBoost | 0.9124 | $25,920 | $15,810 |
| Random Forest | 0.8915 | $28,846 | $18,450 |
| Linear Regression | 0.8880 | $29,304 | $19,250 |

---
**Disclaimer**: This predictive model is provided for informational purposes only. Valuations are based on historical patterns in the Ames Housing dataset.
