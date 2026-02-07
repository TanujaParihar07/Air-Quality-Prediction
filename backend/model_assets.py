

MODEL_NAME = "Prophet_AQI_Forecast_V2.1"
MODEL_TRAINING_DATE = "2025-11-03"  
MODEL_LIBRARY = "Prophet (Meta)"
MODEL_FILE = "air_quality_model.json"



SOURCE_DATA_FILE = "AirQualityUCI.csv"
SOURCE_DATA_NOTES = (
    "Original data source is the UCI Air Quality dataset. "
    "Data was filtered to simulate a single city (New Delhi CO levels) for time-series training. "
    "It is cleaned to handle missing values (Forward Fill) and outliers (IQR capping)."
)


REQUIRED_FEATURES = {
    
    "Prophet Core": ["ds", "y"],
    
  
    "External Regressors": [
        "T",   
        "RH",  
        "is_weekend" 
    ],
}



API_OUTPUT_FORECAST_FIELDS = [
    "date",        
    "aqi",        
    "aqi_lower",  
    "aqi_upper",  
]

API_OUTPUT_POLLUTANT_FIELDS = [
    "PM2.5",      
    "O₃",          
    "NO₂",         
    "CO",          
]



SIMULATION_FALLBACK_NOTE = (
    "If the model fails to load, the API uses a robust simulation based on the MOCK_TIME_SERIES "
    "from aqi_forecast_api.py, ensuring the frontend still functions with realistic data trends."
)

