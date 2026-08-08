from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Load the trained model
model = joblib.load("model.pkl")

app = FastAPI(title="House Price Prediction API")

# Input schema
class HouseData(BaseModel):
    CRIM: float
    ZN: float
    INDUS: float
    CHAS: float
    NOX: float
    RM: float
    AGE: float
    DIS: float
    RAD: float
    TAX: float
    PTRATIO: float
    B: float
    LSTAT: float


@app.get("/")
def home():
    return {"message": "Welcome to House Price Prediction API"}


@app.post("/predict")
def predict(data: HouseData):
    input_data = pd.DataFrame([data.dict()])

    prediction = model.predict(input_data)

    return {
        "predicted_house_price": float(prediction[0])
    }