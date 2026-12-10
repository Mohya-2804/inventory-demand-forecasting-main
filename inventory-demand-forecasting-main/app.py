from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import pandas as pd
from prophet import Prophet
from prophet.make_holidays import make_holidays_df
import pickle
import joblib

# Initialize FastAPI app
app = FastAPI()

# Load pre-trained Prophet model
try:
    model = joblib.load("prophet_model.joblib")
except FileNotFoundError:
    model = None
    print("Warning: Pre-trained Prophet model not found. API will run but forecasting may fail.")

# Input model for predictions
class PredictionInput(BaseModel):
    periods: int
    freq: str = "D"
    country: str

# Home route
@app.get("/")
def read_root():
    return {"message": "Welcome to the Enhanced Prophet Forecasting API"}

# Prediction route
@app.post("/forecast/")
def forecast(input_data: PredictionInput):
    # Check if model is loaded
    if model is None:
        raise HTTPException(status_code=500, detail="Prophet model not loaded. Please ensure model file exists.")
    
    # Validate periods and frequency
    if input_data.periods <= 0:
        raise HTTPException(status_code=400, detail="Periods must be a positive integer.")
    if input_data.freq not in ["D", "W", "M"]:  # Daily, Weekly, Monthly
        raise HTTPException(status_code=400, detail="Frequency must be 'D', 'W', or 'M'.")

    # Create future dataframe
    future = model.make_future_dataframe(periods=input_data.periods, freq=input_data.freq)

    # Add holiday regressors if a country is specified
    if input_data.country:
        try:
            holidays = make_holidays_df(years=range(2015, future['ds'].dt.year.max() + 1), country=input_data.country)
            future = pd.merge(future, holidays, how="left", on="ds")
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid country code or holidays unavailable for the given country.")

    # Generate forecast
    full_forecast = model.predict(future)
    forecast = full_forecast.tail(input_data.periods)[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
    full_forecast = full_forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]

    # Convert to dictionary for JSON response
    result = forecast.to_dict(orient="records")
    full_result = full_forecast.to_dict(orient="records")

    return {
        # "predictions": result,  # Predictions for the specified periods
        "forecast": full_result  # Complete forecast including history and future
    }