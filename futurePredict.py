import pandas as pd
import requests
import joblib
import json
from datetime import date, timedelta

# --- CONFIGURATION ---
SAVED_MODEL_FILE = "trail_status_model.joblib"
SAVED_FEATURES_FILE = "model_features.json"
HISTORICAL_DATA_FILE = "final_training_data.csv" # Needed for lag features
LOCATION_LATITUDE = 39.8237
LOCATION_LONGITUDE = -83.9222
CUSTOM_THRESHOLD = 0.60 # Use the same threshold as in training

def get_weather_forecast(latitude, longitude):
    """Fetches the next 7 days of weather forecast from Open-Meteo."""
    print("--- Fetching 7-Day Weather Forecast ---")
    
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,temperature_2m_mean,apparent_temperature_max,apparent_temperature_min,precipitation_sum,rain_sum,snowfall_sum,precipitation_hours,wind_speed_10m_max,wind_gusts_10m_max,shortwave_radiation_sum,relative_humidity_2m_mean",
        "timezone": "auto",
        "forecast_days": 7
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        df = pd.DataFrame(data['daily'])
        df['Date'] = pd.to_datetime(df['time'])
        print("Successfully fetched weather forecast.")
        return df
    except requests.exceptions.RequestException as e:
        print(f"Error fetching weather forecast: {e}")
        return None

def make_predictions():
    """Loads model, gets forecast, engineers features, and predicts for the next 7 days."""
    
    try:
        model = joblib.load(SAVED_MODEL_FILE)
        with open(SAVED_FEATURES_FILE, 'r') as f:
            model_features = json.load(f)
        
        historical_df = pd.read_csv(HISTORICAL_DATA_FILE).tail(10)
        historical_df['Date'] = pd.to_datetime(historical_df['Date'])
    except FileNotFoundError as e:
        print(f"Error: {e}. Please run the model training script first to create the model file.")
        return

    forecast_df = get_weather_forecast(LOCATION_LATITUDE, LOCATION_LONGITUDE)
    if forecast_df is None:
        return
    
    combined_df = pd.concat([historical_df, forecast_df], ignore_index=True)

    # --- Re-engineer Features on the Combined Dataset ---
    combined_df['precip_lag_1'] = combined_df['precipitation_sum'].shift(1)
    combined_df['precip_lag_2'] = combined_df['precipitation_sum'].shift(2)
    combined_df['temp_mean_lag_1'] = combined_df['temperature_2m_mean'].shift(1)
    combined_df['precip_sum_3_day'] = combined_df['precipitation_sum'].rolling(window=3, min_periods=1).sum()
    combined_df['precip_sum_7_day'] = combined_df['precipitation_sum'].rolling(window=7, min_periods=1).sum()
    combined_df['drying_factor'] = combined_df['temperature_2m_mean'] * combined_df['shortwave_radiation_sum']
    
    combined_df['significant_rain'] = (combined_df['precipitation_sum'] > 1).astype(int)
    rain_groups = combined_df['significant_rain'].eq(1).cumsum()
    combined_df['days_since_sig_rain'] = combined_df.groupby(rain_groups).cumcount()
    
    # --- Predict on the Forecast Portion ---
    prediction_data = combined_df.tail(7).copy()
    
    for col in model_features:
        if col not in prediction_data.columns:
            prediction_data[col] = 0

    X_predict = prediction_data[model_features]
    
    # Get probabilities for BOTH classes: [[P(Closed), P(Open)], ...]
    all_probabilities = model.predict_proba(X_predict)
    
    # --- Display the Detailed Forecast ---
    print("\n--- 7-Day Trail Status Forecast ---")
    
    for i, (index, row) in enumerate(prediction_data.iterrows()):
        prob_closed, prob_open = all_probabilities[i]
        
        # Determine status based on the custom threshold
        if prob_open > CUSTOM_THRESHOLD:
            status = 'Open'
            confidence = prob_open
        else:
            status = 'Closed'
            confidence = prob_closed
            
        day_of_week = row['Date'].strftime('%A')
        date_str = row['Date'].strftime('%Y-%m-%d')
        
        # Key metrics that influenced the decision
        precip_3_day = row['precip_sum_3_day']
        days_since_rain = row['days_since_sig_rain']

        print(f"\n{date_str} ({day_of_week}):")
        print(f"  - Prediction: {status} (Confidence: {confidence:.0%})")
        print(f"  - P(Open): {prob_open:.0%}")
        print(f"  - Key Factors: {precip_3_day:.1f}mm rain in last 3 days, {days_since_rain} days since significant rain.")

if __name__ == "__main__":
    make_predictions()
