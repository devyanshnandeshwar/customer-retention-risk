# Customer Retention Risk Prediction

## Problem Statement
Retaining existing customers is significantly cheaper than acquiring new ones, but predicting exactly when a customer is about to churn in a non-subscription retail environment is challenging. The goal of this project is to build an out-of-time predictive model that identifies customers at high risk of churning, allowing for proactive, targeted retention campaigns. I didn't just want a "black-box" risk score; the business needs to understand *why* a customer is at risk, so explainability is a core requirement.

## Dataset
The project uses the "Online Retail II" dataset from the UCI Machine Learning Repository, containing all transactions occurring for a UK-based and registered, non-store online retail between 01/12/2009 and 09/12/2011.

## Cleaning Decisions
During my exploratory data analysis (EDA), I identified several data quality issues that needed to be addressed to ensure the model learned meaningful patterns:
- **Missing Customer IDs**: I found that **22.77%** of the rows lacked a Customer ID. Since downstream feature engineering (RFM) and modelling are entirely customer-centric, these rows provided zero value and were dropped.
- **Cancellations**: **1.83%** of the rows were cancellations (indicated by an InvoiceNo starting with 'C'). I separated these into a dedicated `returns.csv` file so they wouldn't artificially deflate purchase metrics, but could still be used to build a behavioural `return_rate` feature.
- **Anomalies**: I removed exact duplicate rows to prevent inflated aggregations, and removed rows with Price ≤ 0 as these represent debt write-offs or entry errors rather than genuine revenue.

## Risk Window Definition
In non-subscription retail, churn isn't an explicit cancellation; it's a period of inactivity. To define this, I analyzed the distribution of days between purchases for returning customers:
- **P50 (Median)**: 23 days
- **P75**: 58 days
- **P90**: 130 days

Instead of using a naive threshold on the entire dataset (which causes severe target leakage), I implemented **temporal out-of-time validation**. I used the last **90 days** of the dataset as the label window (roughly corresponding to the P75-P90 range, allowing us to confidently capture churned customers). All features were computed strictly on the data *before* this 90-day window, and a customer was labelled as "Churned" if they made zero purchases during the final 90 days.

## Features
I built a feature table focusing on RFM (Recency, Frequency, Monetary) and behavioural signals:
- **RFM**: `recency_days` (days from last purchase to the snapshot date), `frequency`, `monetary_total`, `monetary_avg_order`
- **Behavioural**: `avg_basket_size`, `n_unique_stockcodes` (product breadth), `return_rate` (using the separated cancellations)
- **Trend**: `spend_trend` (ratio of spend in the 3 months prior to the snapshot vs the 3 months before that)

## Model Comparison Table
I trained and evaluated three models on a stratified 80/20 train/test split. I used a rule-based baseline (churn if frequency < 3 orders) as a sanity check.

| Model | Precision | Recall | F1 Score | ROC-AUC |
|-------|-----------|--------|----------|---------|
| Rule Baseline | 0.7739 | 0.6237 | 0.6907 | 0.7689 |
| Logistic Regression | 0.7936 | 0.7074 | 0.7480 | 0.8003 |
| XGBoost | 0.7541 | 0.7692 | 0.7616 | 0.7948 |

**Conclusion**: I chose **XGBoost** as the final model. While Logistic Regression had a slightly higher precision, XGBoost achieved a better Recall (0.7692) and the highest overall F1 Score (0.7616). In a churn prediction context, recall is highly valuable (we want to catch as many at-risk customers as possible), and tree-based models naturally handle the non-linear interactions between RFM features without needing extensive transformations.

## Explainability
To ensure the model's predictions are actionable, I integrated SHAP (SHapley Additive exPlanations). The global feature importance showed that `recency_days` (26.2%) and `frequency` (20.1%) were the strongest drivers. 

In the dashboard, SHAP is used to generate plain-English explanations for individual predictions (e.g., *"High risk mainly due to: 235 days since last purchase, £6,463 average order value"*), empowering the marketing team to tailor their outreach.

## Deployment
The final product is deployed as a real-time Streamlit dashboard (`app.py`). It features a dark glassmorphism UI, portfolio-level risk summaries (histograms and donut charts), and detailed individual customer profiles complete with gauge charts, key metrics, and interactive SHAP waterfall plots. It also supports CSV uploads for batch scoring new customers.

## Limitations
- **Macro-economic factors**: The model only looks at historical transaction behaviour; it is blind to external factors like seasonality, economic downturns, or competitor promotions.
- **Product lifecycle**: The model doesn't account for the nature of the products bought (e.g., a customer buying a durable good won't return soon, which shouldn't be penalized as churn).
