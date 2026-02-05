# app/api.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import uvicorn

app = FastAPI(title="🤖 ManagerPredict API")

model = joblib.load("models/model.pkl")

class Employee(BaseModel):
    experience: float
    training_hours: float
    education_level: int
    relevent_experience: int

@app.get("/")
def read_root():
    return {"message": "ManagerPredict API - Prédiction démission"}

@app.post("/predict")
def predict_risk(employee: Employee):
    data = pd.DataFrame([employee.dict()])
    risk = model.predict_proba(data)[0, 1]
    
    if risk > 0.7:
        alert = "🚨 URGENT"
    elif risk > 0.4:
        alert = "⚠️ À surveiller"
    else:
        alert = "✅ Stable"
    
    return {
        "risk_score": risk,
        "risk_percent": f"{risk:.1%}",
        "alert": alert,
        "actions": "Entretien RH + Formation" if risk > 0.7 else "Suivi mensuel"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
