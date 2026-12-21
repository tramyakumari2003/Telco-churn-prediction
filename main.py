
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import pandas as pd
import joblib

app = FastAPI(title="Customer Churn Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
MODEL_PATH = Path(__file__).with_name("logistic_churn_model.pkl")
model = joblib.load(MODEL_PATH)
FEATURES = list(model.feature_names_in_)
@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running"
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict")
def predict(customer: dict):

    missing = [f for f in FEATURES if f not in customer]

    if missing:
        raise HTTPException(
            status_code=400,
            detail={"missing_features": missing}
        )

    try:
        input_data = pd.DataFrame(
            [[customer[f] for f in FEATURES]],
            columns=FEATURES
        )

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        churn_index = list(model.classes_).index("Yes")
        churn_probability = float(probabilities[churn_index])

        return {
            "prediction": str(prediction),
            "churn_probability": round(churn_probability * 100, 2),
            "message": (
                "Customer is likely to churn"
                if prediction == "Yes"
                else "Customer is unlikely to churn"
            )
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

