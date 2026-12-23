# Telco Customer Churn Prediction

Predicts whether a telecom customer will churn using Logistic Regression and Random Forest models trained on the Telco Customer Churn dataset. The best model is served through a FastAPI /predict endpoint, which an n8n workflow calls to score customers. Customers scoring above the risk threshold are flagged as high risk and sent a retention email through Gmail SMTP.

## Tech Stack
Python, Pandas, Scikit-learn, FastAPI, n8n, Jupyter Notebook

## Project Structure
- code.ipynb: EDA, feature engineering, model training
- main.py: FastAPI prediction API
- logistic_churn_model.pkl, random_forest_churn_model.pkl: trained models
- churn.json, churnemail.json, churnrisk.json: n8n workflow exports
- archive (12)/: Telco customer churn dataset

## How to Run
pip install fastapi uvicorn scikit-learn pandas
uvicorn main:app --reload

Then import the n8n workflow JSON files into n8n and point the API node to http://127.0.0.1:8000/predict.

## Results
Add your best model accuracy, recall and F1 here.
