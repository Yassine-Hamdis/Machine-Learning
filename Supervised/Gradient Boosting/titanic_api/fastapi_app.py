from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load the best model (replace with actual filename)
MODEL_PATH = "catboost_best_model.pkl"  # Or lightgbm/xgboost based on your best model
model = joblib.load(MODEL_PATH)

# FastAPI app
app = FastAPI(title="Titanic Survival Prediction API")

# Define input schema
class PassengerData(BaseModel):
    pclass: int
    sex: int  # 0 = male, 1 = female
    age: float
    fare: float
    sibsp: int
    parch: int
    embarked: int  # 0=S, 1=C, 2=Q

@app.get("/")
def home():
    return {"message": "Titanic Survival Prediction API is running!"}

@app.post("/predict")
def predict(data: PassengerData):
    features = np.array([[data.pclass, data.sex, data.age, data.fare, data.sibsp, data.parch, data.embarked]])
    
    if "xgboost" in MODEL_PATH:
        import xgboost as xgb
        dmatrix = xgb.DMatrix(features)
        prediction = model.predict(dmatrix)
        pred_class = int(prediction > 0.5)
    elif "lightgbm" in MODEL_PATH:
        prediction = model.predict(features)
        pred_class = int(prediction > 0.5)
    else:  # CatBoost
        prediction = model.predict(features)
        pred_class = int(prediction[0])
    
    return {"prediction": pred_class, "survived": bool(pred_class)}
