

import pandas as pd
import logging
import datetime
import random
import requests 
from math import sin, cos, pi


try:
    from prophet import Prophet
    from prophet.serialize import model_from_json 
except ImportError:
    pass 


PROPHET_MODEL = None
MODEL_FILEPATH = "air_quality_model.json"
DAYS_TO_FORECAST = 7


logger = logging.getLogger(__name__)


WAQI_TOKEN = "55fa026be369fc81cccc238b23456940decb9564" 
WAQI_URL = "https://api.waqi.info/feed/geo:{lat};{lon}/?token={token}" 


MOCK_TIME_SERIES = {
    "New Delhi": [285, 290, 310, 325, 305, 315, 320],
    "Mumbai": [150, 160, 155, 145, 135, 140, 150],
    "Bengaluru": [80, 85, 90, 75, 70, 78, 85],
    "Chennai": [60, 65, 70, 68, 62, 58, 65],
    "Kolkata": [210, 220, 230, 215, 205, 210, 220],
    "Hyderabad": [120, 130, 135, 140, 125, 130, 135],
    "Ahmedabad": [250, 260, 275, 265, 245, 255, 260],
    "Pune": [170, 180, 185, 175, 165, 170, 175],
    "Jaipur": [180, 190, 195, 188, 178, 185, 190],
    "Gwalior": [195, 205, 210, 200, 190, 195, 200], 
    "Chandigarh": [110, 115, 105, 100, 95, 105, 110],
    "Lucknow": [300, 310, 320, 315, 305, 310, 315],
    "Patna": [350, 360, 370, 365, 355, 360, 365],
    "Kanpur": [290, 300, 310, 305, 295, 300, 305],
    "Nagpur": [130, 140, 145, 138, 132, 135, 140],
    "Indore": [155, 160, 165, 158, 152, 155, 160],
    "Surat": [110, 115, 120, 115, 105, 110, 115],
    "Bhopal": [170, 175, 180, 175, 165, 170, 175],
    "Visakhapatnam": [70, 75, 80, 75, 68, 72, 75],
    "Kochi": [55, 60, 65, 60, 55, 58, 62],
    "Guwahati": [105, 110, 115, 110, 100, 105, 110],
}

MOCK_EXOGENOUS_DATA = {
    "New Delhi": {'T': 25, 'RH': 60}, 
    "Mumbai": {'T': 29, 'RH': 75},
    "Bengaluru": {'T': 23, 'RH': 65},
    "Chennai": {'T': 30, 'RH': 70},
    "Kolkata": {'T': 28, 'RH': 72},
    "Hyderabad": {'T': 26, 'RH': 55},
    "Ahmedabad": {'T': 32, 'RH': 50},
    "Pune": {'T': 24, 'RH': 62},
    "Jaipur": {'T': 27, 'RH': 58},
    "Gwalior": {'T': 26, 'RH': 60}, 
    "Chandigarh": {'T': 22, 'RH': 60},
    "Lucknow": {'T': 24, 'RH': 65},
    "Patna": {'T': 26, 'RH': 68},
    "Kanpur": {'T': 25, 'RH': 63},
    "Nagpur": {'T': 27, 'RH': 59},
    "Indore": {'T': 24, 'RH': 60},
    "Surat": {'T': 28, 'RH': 65},
    "Bhopal": {'T': 25, 'RH': 62},
    "Visakhapatnam": {'T': 29, 'RH': 78},
    "Kochi": {'T': 28, 'RH': 80},
    "Guwahati": {'T': 27, 'RH': 75},
}



def load_prophet_model():
    """
    Attempts to load the Prophet model from the specified file.
    If the model cannot be loaded, it defaults to None (Mock Mode).
    """
    global PROPHET_MODEL
    try:
        logger.info(f"Attempting to load Prophet model from {MODEL_FILEPATH}...")
        
        
        if 'model_from_json' in globals(): 
            with open(MODEL_FILEPATH, 'r') as file:
                model = model_from_json(file.read())
                PROPHET_MODEL = model
            logger.info("Prophet Model loaded successfully.")
        else:
            logger.warning("Prophet library missing. Skipping model load.")
            PROPHET_MODEL = None
        

    except FileNotFoundError:
        logger.warning(f"Model file '{MODEL_FILEPATH}' not found. Running in mock mode.")
        PROPHET_MODEL = None
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        PROPHET_MODEL = None

def get_mock_current_aqi(city_name):
    """Generates a slightly randomized current AQI based on the mock anchor data."""
    if city_name in MOCK_TIME_SERIES and MOCK_TIME_SERIES[city_name]:
        base_aqi = MOCK_TIME_SERIES[city_name][-1] 
        return base_aqi + random.randint(-15, 15)
    return 150 + random.randint(-50, 50) 

def is_weekend_flag(date_obj):
    """Returns 1 if the date is Saturday (5) or Sunday (6), and 0 otherwise."""
    weekday = date_obj.weekday()
    return 1 if weekday >= 5 else 0 


def fetch_real_aqi(lat, lon):
    """Fetches real-time AQI from WAQI API using coordinates."""
    
    if WAQI_TOKEN == "YOUR_ACTIVE_TOKEN_HERE" or not WAQI_TOKEN:
        logger.warning("WAQI Token is missing/placeholder. Cannot fetch real AQI.")
        return 0, "No Token (Fallback to Mock)"

    try:
        url = WAQI_URL.format(lat=lat, lon=lon, token=WAQI_TOKEN)
        response = requests.get(url, timeout=5)
        response.raise_for_status() 
        data = response.json()

        if data.get('status') == 'ok' and data['data'].get('aqi') is not None:
            real_aqi = int(data['data']['aqi'])
            if real_aqi > 0:
                logger.info(f"Successfully fetched real AQI: {real_aqi}")
                return real_aqi, "Real-Time AQI (WAQI)"
            
        logger.warning("WAQI response OK but AQI data was invalid/missing. Falling back to mock.")
        return 0, "WAQI Data Missing (Fallback to Mock)"

    except requests.exceptions.RequestException as e:
        logger.error(f"Error calling WAQI API: {e}. Falling back to mock.")
        return 0, "WAQI Error (Fallback to Mock)"



def generate_prediction(city_name, city_lat, city_lon, manual_aqi):
    """
    Generates a 7-day AQI forecast, anchored by a real-time AQI lookup,
    using Prophet if available, otherwise enhanced mock regression.
    """
    global PROPHET_MODEL

    
    current_aqi = 0
    aqi_source = "Unknown"

    if manual_aqi > 0:
        current_aqi = manual_aqi
        aqi_source = "Manual Input"
    else:
        current_aqi, aqi_source = fetch_real_aqi(city_lat, city_lon)
        
        if current_aqi == 0:
            current_aqi = get_mock_current_aqi(city_name)
            aqi_source = f"{aqi_source.split('(')[0].strip()} (Fallback to Mock)"

    logger.info(f"Generating prediction using data for {city_name}, anchored to AQI {current_aqi}.")

    
    if PROPHET_MODEL is not None:
        logger.info("Using REAL Prophet Model for 7-day forecast.")
        
        try:
            
            start_date = datetime.date.today()
            dates = [start_date + datetime.timedelta(days=i) for i in range(DAYS_TO_FORECAST)]
            future_df = pd.DataFrame({'ds': dates})
            future_df['is_weekend'] = future_df['ds'].apply(is_weekend_flag)
            
          
            forecast_df = PROPHET_MODEL.predict(future_df)
            
           
            prediction_offset = current_aqi - forecast_df['yhat'].iloc[0]
            
            
            forecast_data = []
            for i in range(DAYS_TO_FORECAST):
                predicted_aqi = max(1, int(forecast_df['yhat'].iloc[i] + prediction_offset))
                
                
                aqi_lower = max(1, predicted_aqi - 20)
                aqi_upper = predicted_aqi + 20
                
                forecast_data.append({
                    "date": dates[i].strftime("%a"),
                    "aqi": predicted_aqi,
                    "aqi_lower": aqi_lower,
                    "aqi_upper": aqi_upper,
                })
            
            aqi_source = "Prophet Model Forecast"

        except Exception as e:
            logger.error(f"Prophet prediction failed ({e}). Falling back to mock regression.")
           
            PROPHET_MODEL = None


    
    if PROPHET_MODEL is None:
        logger.warning("Using Enhanced Mock Regression for forecast.")
        
        
        base_series = MOCK_TIME_SERIES.get(city_name, [120, 125, 130, 128, 122, 115, 110])
        historical_mean = base_series[0] 
        
        
        current_deviation = current_aqi - historical_mean
        
        forecast_data = []
        start_date = datetime.date.today()
        
        for i in range(DAYS_TO_FORECAST):
            current_date = start_date + datetime.timedelta(days=i)
            
            regression_factor = (DAYS_TO_FORECAST - i) / DAYS_TO_FORECAST
            predicted_aqi = historical_mean + (current_deviation * regression_factor)
            
            predicted_aqi += random.randint(-10, 10)
            
            weekend_factor = 1.05 if is_weekend_flag(current_date) == 1 else 1.0
            predicted_aqi = int(predicted_aqi * weekend_factor)
            
            predicted_aqi = max(1, min(500, predicted_aqi))

            aqi_lower = max(1, predicted_aqi - 20)
            aqi_upper = predicted_aqi + 20
            
            forecast_data.append({
                "date": current_date.strftime("%a"),
                "aqi": int(predicted_aqi),
                "aqi_lower": int(aqi_lower),
                "aqi_upper": int(aqi_upper),
            })


    
    pollutants_data = {
        'PM2.5': { 'value': '0', 'unit': 'µg/m³' },
        'O₃': { 'value': '0', 'unit': 'ppb' },
        'NO₂': { 'value': '0', 'unit': 'ppb' },
        'CO': { 'value': '0', 'unit': 'ppm' }
    }
    
    if city_name in MOCK_EXOGENOUS_DATA:
        T = MOCK_EXOGENOUS_DATA[city_name]['T']
        RH = MOCK_EXOGENOUS_DATA[city_name]['RH']
        
        pm_base = int(current_aqi * (1 - RH/200)) 
        o3_base = int(random.uniform(20, 100) * (T/25))
        
        pollutants_data['PM2.5']['value'] = str(max(10, pm_base))
        pollutants_data['PM2.5']['unit'] = 'µg/m³' 
        
        pollutants_data['O₃']['value'] = str(max(10, o3_base))
        pollutants_data['O₃']['unit'] = 'ppb'

        pollutants_data['NO₂']['value'] = str(random.randint(10, 50))
        pollutants_data['NO₂']['unit'] = 'ppb'

        pollutants_data['CO']['value'] = f"{random.uniform(0.5, 5.0):.1f}"
        pollutants_data['CO']['unit'] = 'ppm'


    return forecast_data, pollutants_data, current_aqi, aqi_source



load_prophet_model()