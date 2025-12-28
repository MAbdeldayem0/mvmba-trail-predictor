# MVMBA Trail Status Predictor

A machine learning project that predicts mountain bike trail status (Open/Closed) based on weather data. Uses historical weather patterns and trail status data to forecast whether trails will be rideable.

## Features

- Scrapes historical weather data from Open-Meteo API
- Fetches trail status history from Google Calendar
- Trains a Gradient Boosting classifier with engineered weather features
- Predicts trail status for the next 7 days

## Project Structure

```
├── dataScrapper.py      # Fetches historical weather and trail status data
├── modelTrainer.py      # Trains and evaluates the ML model
├── futurePredict.py     # Predicts trail status for the next 7 days
└── model_features.json  # Feature list used by the trained model
```

## Installation

```bash
pip install pandas scikit-learn requests google-api-python-client joblib
```

## Configuration

1. Get a Google API key with Calendar API access
2. Edit `dataScrapper.py` and set your `GOOGLE_API_KEY`
3. Update `CALENDAR_ID` with your trail status calendar
4. Adjust `LOCATION_LATITUDE` and `LOCATION_LONGITUDE` for your area

## Usage

### 1. Gather Data
```bash
python dataScrapper.py
```
This fetches 5 years of historical weather data and trail status from the configured Google Calendar.

### 2. Train Model
```bash
python modelTrainer.py
```
Processes the data, engineers features, and trains a Gradient Boosting classifier.

### 3. Make Predictions
```bash
python futurePredict.py
```
Outputs a 7-day forecast with predicted trail status and confidence levels.

## Model Features

The model uses these engineered features:
- Precipitation lag (1 and 2 days)
- Temperature lag
- Rolling precipitation sums (3 and 7 days)
- Drying factor (temperature × solar radiation)
- Days since significant rain

## License

MIT
