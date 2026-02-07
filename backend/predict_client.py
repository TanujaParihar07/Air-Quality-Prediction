import requests
import json


API_URL = "http://127.0.0.1:5000/predict_air_quality"

def get_air_quality_forecast(periods: int):
    """
    Sends a POST request to the ML model API to get a forecast.

    Args:
        periods (int): The number of future days to forecast.
    
    Returns:
        list or None: A list of prediction dictionaries or None if the request failed.
    """
    
   
    payload = {
        "periods": periods
    }

    print(f"Requesting forecast for {periods} days...")

    try:
       
        response = requests.post(
            API_URL, 
            headers={"Content-Type": "application/json"}, 
            data=json.dumps(payload),
            timeout=10 
        )
       
        if response.status_code == 200:
            result = response.json()
            print("Successfully received predictions.")
            return result.get("air_quality_predictions", [])
        else:
            
            print(f"API Error: Status code {response.status_code}")
            print(f"Response Body: {response.text}")
            return None

    except requests.exceptions.ConnectionError:
        print(f"Connection Error: Could not connect to the API at {API_URL}.")
        print("Ensure 'model_api.py' is running in a separate terminal.")
        return None
    except requests.exceptions.Timeout:
        print("Timeout Error: The request took too long to complete.")
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None



if __name__ == "__main__":
    
    forecast_data = get_air_quality_forecast(periods=10)

    if forecast_data:
        print("\n--- 10-Day Air Quality Forecast ---")
        for item in forecast_data:
            print(f"Date: {item['ds']} | Predicted AQI: {item['yhat']}")
    else:
        print("\nFailed to retrieve forecast.")
