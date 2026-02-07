# This script is designed to be run ONCE to train the Prophet model
# and save the output to 'air_quality_model.json', which the Flask app uses.

import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json
import os

# --- Configuration ---
CSV_FILE = 'AirQualityUCI.csv'
MODEL_OUTPUT_FILE = 'air_quality_model.json'
# Assuming the data is formatted like the UCI dataset, 
# where CO(GT) is a good proxy for air quality level/AQI.
TARGET_COLUMN = 'CO(GT)' 
DATE_COLUMN = 'Date'
TIME_COLUMN = 'Time'

def preprocess_data(df):
    """Cleans data and formats it for Prophet (ds, y columns)."""
    
    # 1. Handle missing values (Prophet requires no NaNs)
    # Using forward fill, but more advanced imputation methods (like KNN) 
    # would be needed for true production quality.
    df = df.fillna(method='ffill') 
    
    # 2. Combine Date and Time into a single datetime column
    # The original UCI dataset uses 'DD/MM/YYYY' and 'HH.MM.SS', which needs specific parsing.
    # Note: Prophet expects the timezone to be handled, but we ignore it here for simplicity.
    df[DATE_COLUMN] = df[DATE_COLUMN].astype(str)
    df[TIME_COLUMN] = df[TIME_COLUMN].astype(str).str.replace('.', ':', regex=False)
    
    # Create combined datetime string
    df['Datetime'] = df[DATE_COLUMN] + ' ' + df[TIME_COLUMN]
    
    # Convert to pandas datetime objects
    # Handle the specific 'DD/MM/YYYY' format:
    df['ds'] = pd.to_datetime(df['Datetime'], format='%d/%m/%Y %H:%M:%S', errors='coerce')
    
    # Drop rows where datetime conversion failed
    df.dropna(subset=['ds'], inplace=True)
    
    # 3. Select the target variable and rename columns for Prophet
    df['y'] = pd.to_numeric(df[TARGET_COLUMN], errors='coerce')

    # Filter out remaining NaNs and any impossible/extreme values (like -200 found in some UCI versions)
    df.dropna(subset=['y'], inplace=True)
    df = df[df['y'] > 0] 
    
    # Final dataframe with only the required columns
    df_prophet = df[['ds', 'y']].copy()
    
    # Sort by datetime (Prophet requirement)
    df_prophet.sort_values(by='ds', inplace=True)
    
    return df_prophet

def train_and_save():
    """Main function to train and save the model."""
    print(f"Starting model training process for {CSV_FILE}...")
    
    # Check if the input file exists
    if not os.path.exists(CSV_FILE):
        print(f"FATAL ERROR: Dataset file '{CSV_FILE}' not found.")
        print("Please ensure the dataset is downloaded and saved in the 'backend' directory.")
        return

    # 1. Load Data
    try:
        data = pd.read_csv(CSV_FILE, sep=';', decimal=',')
        print(f"Data loaded successfully. Total rows: {len(data)}")
    except Exception as e:
        print(f"FATAL ERROR: Failed to read CSV file. Check delimiter and file format. Error: {e}")
        return

    # 2. Preprocess Data
    data_for_prophet = preprocess_data(data)
    print(f"Data preprocessed. Rows used for training: {len(data_for_prophet)}")
    
    if len(data_for_prophet) < 20:
        print("FATAL ERROR: Insufficient data remaining after cleaning for model training.")
        return

    # 3. Train Prophet Model
    # Note: Prophet should be initialized with seasonalities appropriate for the data frequency
    # Assuming hourly data based on original UCI structure (freq='H' or just default)
    model = Prophet(
        seasonality_mode='multiplicative',
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=True
    )
    
    # Fit the model
    model.fit(data_for_prophet)
    print("Prophet model trained successfully.")

    # 4. Serialize and Save Model
    try:
        with open(MODEL_OUTPUT_FILE, 'w') as f:
            f.write(model_to_json(model))
        print(f"SUCCESS: Trained model saved to '{MODEL_OUTPUT_FILE}'.")
        print("You can now run 'python app.py' to start the prediction server.")
    except Exception as e:
        print(f"FATAL ERROR: Failed to save the model. Error: {e}")

if __name__ == '__main__':
    train_and_save()
