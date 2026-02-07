import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json
import datetime
from sklearn.preprocessing import MinMaxScaler
import numpy as np


MODEL_FILEPATH = "air_quality_model.json"
DATA_FILEPATH = "AirQualityUCI.csv"
TARGET_CITY = "New Delhi"

CITY_FILTER = TARGET_CITY.lower()



def load_and_preprocess_data(filepath, city_filter):
    """
    Loads, cleans, transforms, and prepares data for Prophet training,
    including Outlier Detection and Feature Engineering.
    """
    try:
      
        df = pd.read_csv(filepath, parse_dates=True)
   
        df['ds'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])

        
        df = df[df['CO(GT)'] > 0] 
        df['y'] = df['CO(GT)'] * 50 
        
       
        if 'City' not in df.columns:
            print("WARNING: 'City' column not found in CSV. Assigning all data to mock city filter.")
            df['City'] = CITY_FILTER
        
        df = df[df['City'].str.lower() == city_filter]
        
        
        df = df[['ds', 'y', 'T', 'RH']].copy()

       
        df = df.fillna(method='ffill').dropna()

        
        Q1 = df['y'].quantile(0.25)
        Q3 = df['y'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        
        initial_rows = len(df)
        df = df[(df['y'] >= lower_bound) & (df['y'] <= upper_bound)]
        print(f"Removed {initial_rows - len(df)} outliers using IQR (y).")

       
        df['day_of_week'] = df['ds'].dt.dayofweek
        
    
        scaler = MinMaxScaler()
        df[['T', 'RH']] = scaler.fit_transform(df[['T', 'RH']])

        return df, scaler
    
    except Exception as e:
        print(f"FATAL ERROR during data loading and preprocessing: {e}")
        return pd.DataFrame(), None


print("Starting model training process for Prophet AQI Model...")


df_train, scaler = load_and_preprocess_data(DATA_FILEPATH, CITY_FILTER)

if df_train.empty:
    print("Training failed: Training DataFrame is empty after preprocessing.")
else:
    print(f"Data preprocessed and features engineered. Rows used for training: {len(df_train)}")

   
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=True,
        seasonality_prior_scale=10.0, 
        changepoint_prior_scale=0.05
    )

  
    model.add_regressor('T')
    model.add_regressor('RH')
    model.add_regressor('day_of_week') 
   
    try:
        model.fit(df_train)
        print("Prophet model trained successfully.")

        
        with open(MODEL_FILEPATH, 'w') as f:
            f.write(model_to_json(model))
        
        print(f"SUCCESS: Trained model saved to '{MODEL_FILEPATH}'.")
        print("You can now run 'python app.py' to start the prediction server with the new, improved model.")

    except Exception as e:
        print(f"ERROR: Prophet model training failed: {e}")

