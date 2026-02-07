import pandas as pd
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import logging
import math
import datetime


from aqi_forecast_api import generate_prediction, load_prophet_model, get_mock_current_aqi


logging.basicConfig(level=logging.INFO, 
                    format='[%(asctime)s] %(levelname)s: %(message)s', 
                    datefmt='%Y-%m-%d %H:%M:%S')


app = Flask(__name__, template_folder='../frontend', static_folder='../frontend/static')

CORS(app) 

CITIES_AVAILABLE = [
    "New Delhi", "Mumbai", "Bengaluru", "Chennai", "Kolkata", "Hyderabad",
    "Ahmedabad", "Pune", "Jaipur", "Gwalior", "Chandigarh", "Lucknow",
    "Patna", "Kanpur", "Nagpur", "Indore", "Surat", "Bhopal",
    "Visakhapatnam", "Kochi", "Guwahati"
]


MOCK_CITY_COORDINATES = {
    "New Delhi": {"lat": 28.6139, "lon": 77.2090, "aqi": 320},
    "Mumbai": {"lat": 19.0760, "lon": 72.8777, "aqi": 160},
    "Bengaluru": {"lat": 12.9716, "lon": 77.5946, "aqi": 95},
    "Chennai": {"lat": 13.0827, "lon": 80.2707, "aqi": 65},
    "Kolkata": {"lat": 22.5726, "lon": 88.3639, "aqi": 210},
    "Hyderabad": {"lat": 17.3850, "lon": 78.4867, "aqi": 140},
    "Ahmedabad": {"lat": 23.0225, "lon": 72.5714, "aqi": 250},
    "Pune": {"lat": 18.5204, "lon": 73.8567, "aqi": 180},
    "Jaipur": {"lat": 26.9124, "lon": 75.7873, "aqi": 190},
    "Gwalior": {"lat": 26.2183, "lon": 78.1828, "aqi": 200},
    "Chandigarh": {"lat": 30.7333, "lon": 76.7794, "aqi": 155},
    "Lucknow": {"lat": 26.8467, "lon": 80.9462, "aqi": 220},
    "Patna": {"lat": 25.5941, "lon": 85.1376, "aqi": 230},
    "Kanpur": {"lat": 26.4499, "lon": 80.3319, "aqi": 240},
    "Nagpur": {"lat": 21.1458, "lon": 79.0882, "aqi": 175},
    "Indore": {"lat": 22.7196, "lon": 75.8577, "aqi": 110},
    "Surat": {"lat": 21.1702, "lon": 72.8311, "aqi": 130},
    "Bhopal": {"lat": 23.2599, "lon": 77.4126, "aqi": 105},
    "Visakhapatnam": {"lat": 17.6868, "lon": 83.2185, "aqi": 55},
    "Kochi": {"lat": 9.9312, "lon": 76.2673, "aqi": 40},
    "Guwahati": {"lat": 26.1445, "lon": 91.7362, "aqi": 100}
}




def calculate_distance(lat1, lon1, lat2, lon2):
    """Calculates distance (haversine) between two coordinates in kilometers."""
    R = 6371 
    dLat = math.radians(lat2 - lat1)
    dLon = math.radians(lon2 - lon1)
    lat1 = math.radians(lat1)
    lat2 = math.radians(lat2)

    a = math.sin(dLat / 2) * math.sin(dLat / 2) + \
        math.cos(lat1) * math.cos(lat2) * \
        math.sin(dLon / 2) * math.sin(dLon / 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def get_nearest_city(current_lat, current_lon):
    """Finds the closest city in MOCK_CITY_COORDINATES to the given coordinates."""
    nearest_city = None
    min_distance = float('inf')

    for city, data in MOCK_CITY_COORDINATES.items():
        distance = calculate_distance(current_lat, current_lon, data['lat'], data['lon'])

        if distance < min_distance:
            min_distance = distance
            
            nearest_city = {"name": city, "aqi": data['aqi'], "distance_km": round(min_distance, 2)}
    
    return nearest_city

def get_city_coords(city_name):
    """Retrieves latitude and longitude for a given city from the mock data."""
    if city_name in MOCK_CITY_COORDINATES:
        data = MOCK_CITY_COORDINATES[city_name]
        return data['lat'], data['lon']
    return None, None


load_prophet_model()


@app.route('/')
def index():
    """Renders the main HTML page (login/dashboard) from the frontend folder."""
    return render_template('index.html')

@app.route('/api/cities', methods=['GET'])
def list_cities():
    """Returns the sorted list of cities supported by the prediction model."""
    try:
        sorted_cities = sorted(CITIES_AVAILABLE)
        app.logger.info("Successfully served city list.")
        return jsonify(sorted_cities)
    
    except Exception as e:
        app.logger.error(f"Error fetching city list: {e}")
        return jsonify({"error": "Could not retrieve list of cities."}), 500

@app.route('/api/nearest-city', methods=['GET'])
def nearest_city_api():
    """
    Accepts lat/lon, finds the nearest supported city, and returns its details.
    """
    lat_raw = request.args.get('lat')
    lon_raw = request.args.get('lon')

    try:
        current_lat = float(lat_raw)
        current_lon = float(lon_raw)
    except (TypeError, ValueError):
        app.logger.warning("Nearest city request failed: Invalid lat/lon parameters.")
        return jsonify({"error": "Missing or invalid 'lat' or 'lon' URL parameter."}), 400

    nearest = get_nearest_city(current_lat, current_lon)
    
    if nearest:
        app.logger.info(f"Found nearest city: {nearest['name']} at {nearest['distance_km']} km.")
        return jsonify(nearest)
    else:
        app.logger.warning("No nearby city found in the supported list.")
        return jsonify({"error": "No nearby city found in the supported list."}), 404



@app.route('/predict', methods=['GET'])
def predict_api():
    """
    API Endpoint to get the 7-day AQI forecast, anchored by a real-time AQI lookup.
    """
    city_name = request.args.get('city')
    manual_aqi_raw = request.args.get('current_aqi')

    if not city_name:
        app.logger.warning("Prediction request failed: Missing 'city' parameter.")
        return jsonify({"error": "Missing 'city' URL parameter."}), 400
    
    if city_name not in CITIES_AVAILABLE:
        app.logger.warning(f"Prediction request for unsupported city: {city_name}")
        return jsonify({"error": f"City '{city_name}' is not supported by the model."}), 404

   
    city_lat, city_lon = get_city_coords(city_name)
    if city_lat is None:
        app.logger.error(f"Coordinates missing for supported city: {city_name}")
        return jsonify({"error": f"Internal configuration error: Coordinates for {city_name} are missing."}), 500

    
    manual_aqi = 0
    try:
        manual_aqi = int(manual_aqi_raw) if manual_aqi_raw and int(manual_aqi_raw) > 0 else 0
    except ValueError:
        pass 

    app.logger.info(f"Processing prediction for {city_name} (Lat:{city_lat}, Lon:{city_lon}).")

   
    try:
        
        forecast_data, pollutants_data, current_aqi_used, aqi_source = \
            generate_prediction(city_name, city_lat, city_lon, manual_aqi)
        
        
        return jsonify({
            "city": city_name,
            "current_aqi": current_aqi_used,
            "aqi_source": aqi_source,
            "pollutants": pollutants_data,
            "forecast": forecast_data
        })
    except Exception as e:
        app.logger.error(f"Error processing prediction for {city_name}: {e}", exc_info=True)
        return jsonify({"error": f"Internal prediction service error: {str(e)}."}), 500


if __name__ == '__main__':
   
    app.logger.info("Starting Flask AQI Prediction API on http://127.0.0.1:5000/")
    app.run(debug=True, host='0.0.0.0', port=5000)