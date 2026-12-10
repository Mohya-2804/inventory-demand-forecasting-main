from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
from datetime import datetime
from prophet import Prophet
import holidays
from enum import Enum

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define available categories using Enum for validation
class SalesCategory(str, Enum):
    TOTAL = "total"
    FOOD = "food"
    HOUSEHOLD = "household"
    HOBBIES = "hobbies"

# Load all pre-trained Prophet models
models = {}
try:
    models["total"] = joblib.load('total_sales.pkl')
except FileNotFoundError:
    models["total"] = None
    
try:
    models["food"] = joblib.load('food_sales.pkl')
except FileNotFoundError:
    models["food"] = None
    
try:
    models["household"] = joblib.load('household_sales.pkl')
except FileNotFoundError:
    models["household"] = None
    
try:
    models["hobbies"] = joblib.load('hobbies_sales.pkl')
except FileNotFoundError:
    models["hobbies"] = None

# Define the input data model with category
class InputData(BaseModel):
    category: SalesCategory
    start_date: str  # 'YYYY-MM-DD'
    periods: int  # Number of periods to forecast
    frequency: str  # Frequency (e.g., 'D' for daily)
    country: str  # Country for holidays (e.g., 'US')

# Function to get country-specific holidays
def get_country_holidays(country: str, years: range):
    try:
        if country == 'US':
            country_holidays = holidays.UnitedStates(years=years)
        else:
            raise ValueError(f"Holidays for country '{country}' are not supported.")
        
        holidays_df = pd.DataFrame(list(country_holidays.items()), columns=['ds', 'holiday'])
        return holidays_df
    except Exception as e:
        raise ValueError(f"Error fetching holidays for {country}: {str(e)}")

@app.post("/forecast")
async def predict(input_data: InputData):
    try:
        # Get the appropriate model based on category
        model = models.get(input_data.category)
        if model is None:
            raise ValueError(f"Model not available for category: {input_data.category}. Please ensure the model file exists.")

        # Parse the input date and frequency
        start_date = datetime.strptime(input_data.start_date, '%Y-%m-%d')
        periods = input_data.periods
        frequency = input_data.frequency
        country = input_data.country

        # Get holidays for the given country and years
        years = range(start_date.year, start_date.year + 10)
        country_holidays = get_country_holidays(country, years)

        # Ensure the historical data is available
        if model.history is None or model.history.empty:
            raise ValueError(f"Model history is empty or not available for category: {input_data.category}")

        # Create future dataframe starting from the specified start_date
        future = pd.date_range(start=start_date, periods=periods, freq=frequency)

        # Create a DataFrame for future dates in the required format
        future_df = pd.DataFrame(future, columns=['ds'])

        # Ensure the future_df has data
        if future_df.empty:
            raise ValueError(f"No future dates available after the start date: {start_date}")

        # Create the Prophet forecaster with holidays
        forecaster = Prophet(holidays=country_holidays)
        forecaster.add_country_holidays(country_name=country)

        # Re-fit the model with holidays and data
        forecaster.fit(model.history)

        # Make predictions
        forecast = forecaster.predict(future_df)

        # Ensure there is data in the forecast
        if forecast.empty:
            raise ValueError("Forecast has no rows.")

        # Limit the forecast to the specified periods
        forecast_results = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].head(periods)

        # Remove the time portion from the 'ds' column
        forecast_results['ds'] = forecast_results['ds'].dt.strftime('%Y-%m-%d')

        # Add category to the response
        response = {
            "category": input_data.category,
            "forecasts": forecast_results.to_dict(orient='records')
        }

        return response

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")

@app.get("/")
async def root():
    return {"message": "Sales Forecasting API", "endpoints": ["/forecast", "/categories"]}

# Add an endpoint to get available categories
@app.get("/categories")
async def get_categories():
    return {"categories": [category.value for category in SalesCategory]}
