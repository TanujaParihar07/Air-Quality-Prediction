import pandas as pd
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from prophet.serialize import model_from_json 


from aqi_forecast_api import generate_prediction, load_prophet_model


app = Flask(__name__, template_folder='../frontend', static_folder='../frontend/static')
CORS(app) 


load_prophet_model()



@app.route('/')
def index():
    """Renders the main HTML page."""
    
    return render_template('index.html')


@app.route('/api/forecast', methods=['GET'])
def forecast_api():
    """
    API Endpoint to get the 7-day AQI forecast for a specific city.
    Expected URL parameters:
    - city: The name of the city (e.g., "New Delhi")
    - current_aqi: The current reported AQI value
    """
    
    city_name = request.args.get('city')
    current_aqi = request.args.get('current_aqi', type=int)

    if not city_name or current_aqi is None:
        return jsonify({"error": "Missing 'city' or 'current_aqi' URL parameters."}), 400

    try:
       
        forecast_data = generate_prediction(city_name, current_aqi)
        
       
        return jsonify({
            "city": city_name,
            "forecast": forecast_data
        })
    except Exception as e:
        print(f"Error processing forecast for {city_name}: {e}")
       
        return jsonify({"error": "Internal server error during prediction. Check server console."}), 500


if __name__ == '__main__':
    
    print("Starting Flask AQI Forecast API on http://127.0.0.1:5000/")
    app.run(debug=True, host='0.0.0.0', port=5000)
