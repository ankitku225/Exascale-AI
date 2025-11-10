import pickle
import pandas as pd
import numpy as np
import json
import requests
from datetime import datetime
import os
import sys

# --- 1. CONFIGURATION (API Key, Location, and Paths) ---
# API Key provided by the user
API_KEY = "c4c3715e55bfa208e1d324af2705c68c"
LATITUDE = 23.79  # Dhanbad, Jharkhand
LONGITUDE = 86.43
WEATHER_API_URL = "http://api.openweathermap.org/data/2.5/forecast" # 5-day / 3-hour forecast API

# Feature list the model expects (must match training features)
FEATURES = [
    'Load_Lag_144', 'Temperature', 'Humidity', 'WindSpeed', 
    'Hour_sin', 'Hour_cos', 'DayOfWeek', 'IsHoliday'
]

# --- 2. LOCALIZED HOLIDAY DATA SOURCE ---
def get_dhanbad_holidays(year):
    """
    Returns a set of specific localized and state holidays for Dhanbad, Jharkhand.
    """
    
    # Using the year of the current prediction run
    year_str = str(year)
    
    # Consolidated list based on provided images (Jharkhand State + BCCL Coalfield)
    all_holidays = {
        # National/State Holidays (High-impact)
        f'{year_str}-01-26', # Republic Day
        f'{year_str}-03-25', # Holi 
        f'{year_str}-04-11', # Sarhul 
        f'{year_str}-08-15', # Independence Day
        f'{year_str}-10-02', # Gandhi Jayanti
        f'{year_str}-11-15', # Birsa Munda Jayanti (State Foundation Day)
        f'{year_str}-12-25', # Christmas
        
        # BCCL Coalfield Specific / Regional Industrial Closures
        f'{year_str}-01-01', # New Year's Day 
        f'{year_str}-05-01', # May Day 
        f'{year_str}-10-09', # Maha Ashtami/Durga Puja
        f'{year_str}-10-10', # Maha Navami/Durga Puja
        f'{year_str}-10-11', # Vijaya Dashami/Durga Puja
    }

    # Convert all strings to datetime objects for comparison
    return set(pd.to_datetime(list(all_holidays)).normalize())

# --- 3. REAL WEATHER API FETCHING LOGIC ---
def fetch_weather_forecast(blocks=144):
    """Fetches 5-day weather data from OWM and interpolates it to 10-min frequency."""
    
    params = {
        'lat': LATITUDE,
        'lon': LONGITUDE,
        'appid': API_KEY,
        'units': 'metric'
    }
    
    try:
        response = requests.get(WEATHER_API_URL, params=params)
        response.raise_for_status() 
    except requests.exceptions.RequestException as e:
        # Crucial fallback: If API fails, return None, and feature generator uses historical average.
        sys.stderr.write(f"Weather API Error: {e}. Falling back to historical average.\n")
        return None 
        
    data = response.json()
    forecast_list = data.get('list', [])

    weather_df = pd.DataFrame({
        'Datetime': [pd.to_datetime(item['dt'], unit='s') for item in forecast_list], 
        'Temperature': [item['main']['temp'] for item in forecast_list],
        'Humidity': [item['main']['humidity'] for item in forecast_list],
        'CloudCover': [item['clouds']['all'] for item in forecast_list],
        'WindSpeed': [item['wind']['speed'] for item in forecast_list],
    }).set_index('Datetime')

    # Determine the forecast range (144 blocks starting 10 minutes from now)
    start_time = pd.Timestamp.now().ceil('10min')
    forecast_range = pd.date_range(start=start_time, periods=blocks, freq='10T')

    # Interpolate the 3-hourly weather data to the 10-minute forecast range
    weather_10min = weather_df.reindex(weather_df.index.union(forecast_range)).interpolate(method='time').reindex(forecast_range)
    
    return weather_10min.head(blocks)

# --- 4. FEATURE GENERATION & PREDICTION LOGIC ---
def get_future_features_and_predict(last_known_features, model, blocks=144):
    
    # 1. Fetch external data and constants
    start_datetime = last_known_features.index[-1]
    real_weather_forecast = fetch_weather_forecast(blocks)
    
    # Get localized holidays for the current year
    dhanbad_holidays = get_dhanbad_holidays(datetime.now().year) 

    # 2. Setup features DataFrame
    future_index = pd.date_range(start=start_datetime + pd.Timedelta(minutes=10), periods=blocks, freq='10T')
    future_features = pd.DataFrame(index=future_index, columns=FEATURES)

    # Fallback averages from the last known data (for when API fails)
    temp_avg = last_known_features['Temperature'].mean()
    humi_avg = last_known_features['Humidity'].mean()
    wind_avg = last_known_features['WindSpeed'].mean()
    initial_lag_value = last_known_features['Load_Lag_144'].mean() 
    
    for timestamp in future_index:
        hour = timestamp.hour
        
        # --- Time and Holiday Features ---
        future_features.loc[timestamp, 'Hour_sin'] = np.sin(2 * np.pi * hour / 24)
        future_features.loc[timestamp, 'Hour_cos'] = np.cos(2 * np.pi * hour / 24)
        future_features.loc[timestamp, 'DayOfWeek'] = timestamp.dayofweek
        future_features.loc[timestamp, 'IsHoliday'] = 1 if timestamp.normalize() in dhanbad_holidays else 0
        
        # --- Weather Features (Using real data or fallback average) ---
        if real_weather_forecast is not None and timestamp in real_weather_forecast.index:
            future_features.loc[timestamp, 'Temperature'] = real_weather_forecast.loc[timestamp, 'Temperature']
            future_features.loc[timestamp, 'Humidity'] = real_weather_forecast.loc[timestamp, 'Humidity']
            future_features.loc[timestamp, 'WindSpeed'] = real_weather_forecast.loc[timestamp, 'WindSpeed']
            # CloudCover is fetched but not used by model; we save it for API output
            future_features.loc[timestamp, 'CloudCover'] = real_weather_forecast.loc[timestamp, 'CloudCover']
        else:
            # If weather API failed, use the historical average fallback
            future_features.loc[timestamp, 'Temperature'] = temp_avg
            future_features.loc[timestamp, 'Humidity'] = humi_avg
            future_features.loc[timestamp, 'WindSpeed'] = wind_avg
            future_features.loc[timestamp, 'CloudCover'] = 0 # Assume 0 cloud cover for failed API
            
        # --- Lag Feature (Constant Lag for Prototype) ---
        future_features.loc[timestamp, 'Load_Lag_144'] = initial_lag_value

    # Run Prediction
    predictions = model.predict(future_features[FEATURES])

    # Combine predictions and weather for API output
    future_features['Total_Demand_MW'] = predictions
    
    return future_features

# --- 5. MAIN EXECUTION SCRIPT ---
if __name__ == '__main__':
    try:
        # Paths are relative to the Docker /app root
        MODEL_PATH = 'forecaster.pkl'
        DATA_PATH = 'utility_consumption_features.csv'

        # Load Model and Data
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        
        # Load the last 15 days of known data for feature initialization
        df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
        TEST_SIZE = 15 * 144
        last_data = df.iloc[-TEST_SIZE:]
        
    except FileNotFoundError:
        print(json.dumps({"error": "CRITICAL: Model or data file not found. Ensure training was run."}))
        sys.exit(1)
    except Exception as e:
        print(json.dumps({"error": f"CRITICAL: Initialization failed: {str(e)}"}))
        sys.exit(1)

    try:
        # Generate features, run prediction, and get full forecast DataFrame
        full_forecast_df = get_future_features_and_predict(last_data, model)
        
        # Extract ALL required data for the single JSON output
        forecast_data = {
            "timestamps": full_forecast_df.index.strftime('%Y-%m-%d %H:%M:%S').tolist(),
            "demand_mw": [round(p, 2) for p in full_forecast_df['Total_Demand_MW'].tolist()],
            "temperature_c": [round(t, 2) for t in full_forecast_df['Temperature'].tolist()],
            "humidity_perc": [round(h, 2) for h in full_forecast_df['Humidity'].tolist()],
            "cloud_cover_perc": [round(c, 2) for c in full_forecast_df['CloudCover'].tolist()] 
        }

        # Print the final JSON output to stdout for the Node.js process to capture
        print(json.dumps(forecast_data))

    except Exception as e:
        print(json.dumps({"error": f"Prediction failed during feature generation/model run: {str(e)}"}))
        sys.exit(1)