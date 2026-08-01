# Customer Retention Risk

A data-science project for predicting and analysing customer churn risk using machine learning.

## Project Structure

```
customer-retention-risk/
├── data/            # Raw and processed data files
├── notebooks/       # Jupyter / exploratory notebooks
├── src/             # Source code (features, models, utils)
├── app.py           # Streamlit application entry point
├── README.md
└── requirements.txt
```

## Getting Started

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Linux / macOS

# Install dependencies
pip install -r requirements.txt

# Launch the Streamlit dashboard
streamlit run app.py
```

## Tech Stack

| Library | Purpose |
|---------|---------|
| pandas / numpy | Data manipulation |
| scikit-learn | ML pipelines & metrics |
| xgboost | Gradient-boosted models |
| shap | Model explainability |
| streamlit | Interactive dashboard |
| plotly | Visualisations |
| openpyxl | Excel I/O |
