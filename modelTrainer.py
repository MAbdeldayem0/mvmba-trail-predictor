import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import json
import warnings

warnings.simplefilter(action='ignore', category=pd.errors.SettingWithCopyWarning)

WEATHER_DATA_FILE = "historical_weather_data.csv"
TRAIL_STATUS_FILE = "trail_status_history.csv"
FINAL_DATASET_FILE = "final_training_data.csv"
SAVED_MODEL_FILE = "trail_status_model.joblib"
SAVED_FEATURES_FILE = "model_features.json"

def prepare_data(weather_file, status_file):
    print("--- Step 1: Loading and Preparing Data ---")
    try:
        weather_df = pd.read_csv(weather_file)
        status_df = pd.read_csv(status_file)
    except FileNotFoundError as e:
        print(f"Error: {e}. Please run the data gathering script first.")
        return None

    weather_df['Date'] = pd.to_datetime(weather_df['time'])
    status_df['Date'] = pd.to_datetime(status_df['Date'])
    
    full_date_range = pd.date_range(start=weather_df['Date'].min(), end=weather_df['Date'].max())
    master_df = pd.DataFrame(full_date_range, columns=['Date'])
    
    master_df = pd.merge(master_df, weather_df, on='Date', how='left')
    master_df = pd.merge(master_df, status_df[['Date', 'Status']], on='Date', how='left')
    
    master_df['Status'].fillna(method='ffill', inplace=True)
    master_df.dropna(subset=['Status'], inplace=True)
    print("Forward-filled trail status.")
    
    print("Engineering features...")
    master_df['precip_lag_1'] = master_df['precipitation_sum'].shift(1)
    master_df['precip_lag_2'] = master_df['precipitation_sum'].shift(2)
    master_df['temp_mean_lag_1'] = master_df['temperature_2m_mean'].shift(1)
    master_df['precip_sum_3_day'] = master_df['precipitation_sum'].rolling(window=3, min_periods=1).sum()
    master_df['precip_sum_7_day'] = master_df['precipitation_sum'].rolling(window=7, min_periods=1).sum()
    master_df['drying_factor'] = master_df['temperature_2m_mean'] * master_df['shortwave_radiation_sum']
    
    master_df['significant_rain'] = (master_df['precipitation_sum'] > 1).astype(int)
    rain_groups = master_df['significant_rain'].eq(1).cumsum()
    master_df['days_since_sig_rain'] = master_df.groupby(rain_groups).cumcount()
    
    master_df.dropna(inplace=True)
    print("Feature engineering complete.")
    
    master_df.to_csv(FINAL_DATASET_FILE, index=False)
    print(f"Final combined dataset saved to '{FINAL_DATASET_FILE}'")
    return master_df


def train_and_evaluate_model(df):
    print("\n--- Step 2: Training and Evaluating the Model ---")
    
    # ... (feature list and target definition remains the same) ...
    features = [
        'precip_lag_1', 'precip_lag_2', 'temp_mean_lag_1',
        'precip_sum_3_day', 'precip_sum_7_day', 'precipitation_sum',
        'temperature_2m_mean', 'shortwave_radiation_sum', 
        'relative_humidity_2m_mean', 'drying_factor', 'days_since_sig_rain'
    ]
    target = 'Status'

    X = df[features]
    y = df[target]

    # --- NEW: Create Sample Weights ---
    # Create a base weight of 1 for every day.
    # Then, add extra weight based on the 3-day precipitation sum.
    # The 'weight_scale' is a value you can tune to increase emphasis.
    weight_scale = 2.0 
    sample_weights = 1 + (df['precip_sum_3_day'] * weight_scale)
    # --- End of New Section ---

    # Split the data chronologically (80% train, 20% test)
    split_index = int(len(X) * 0.8)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    
    # Also split the sample weights
    sample_weights_train = sample_weights[:split_index]

    print(f"Training on {len(X_train)} days, testing on {len(X_test)} days.")

    model = GradientBoostingClassifier(n_estimators=100, random_state=42, learning_rate=0.1, max_depth=3)
    
    # --- Pass the weights to the model during training ---
    model.fit(X_train, y_train, sample_weight=sample_weights_train)
    
    probabilities = model.predict_proba(X_test)[:, 1]
    CUSTOM_THRESHOLD = 0.60
    y_pred = ['Open' if prob > CUSTOM_THRESHOLD else 'Closed' for prob in probabilities]
    
    print("\n--- MODEL EVALUATION ---")
    print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # --- SAVE THE TRAINED MODEL AND FEATURES ---
    print("\n--- Saving Model and Feature List ---")
    joblib.dump(model, SAVED_MODEL_FILE)
    with open(SAVED_FEATURES_FILE, 'w') as f:
        json.dump(features, f)
    print(f"Model saved to '{SAVED_MODEL_FILE}'")
    print(f"Feature list saved to '{SAVED_FEATURES_FILE}'")

if __name__ == "__main__":
    master_dataset = prepare_data(WEATHER_DATA_FILE, TRAIL_STATUS_FILE)
    if master_dataset is not None:
        train_and_evaluate_model(master_dataset)
