from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from model_pipeline import load_model, predict

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="Churn Prediction API")
model = load_model(MODEL_PATH)


class Features(BaseModel):
    CreditScore: int
    Gender: int            # 0 = Female, 1 = Male (à vérifier avec prepare_data)
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.get("/")
def root():
    return {"status": "API is running"}


@app.post("/predict")
def predict_route(features: Features):
    """Effectue une prédiction à partir des caractéristiques fournies."""
    try:
        prediction = predict(model, features.model_dump())
        return {"prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")
