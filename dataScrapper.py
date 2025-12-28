import pandas as pd
import requests
from datetime import date, datetime, timedelta
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

# --- CONFIGURATION ---
# 1. PASTE YOUR GOOGLE API KEY HERE:
GOOGLE_API_KEY = "YOUR_GOOGLE_API_KEY_HERE"

# 2. CALENDAR AND LOCATION DETAILS
CALENDAR_ID = "mombastatus@gmail.com"
LOCATION_LATITUDE = 39.8237
LOCATION_LONGITUDE = -83.9222
LOCATION_NAME = "Fairborn OH"

# 3. FILENAMES FOR RAW DATA OUTPUT
WEATHER_DATA_FILE = "historical_weather_data.csv"
TRAIL_STATUS_FILE = "trail_status_history.csv"

def get_historical_weather(latitude, longitude, location_name, filename):
    """Fetches 3 years of daily historical weather data and saves it to a CSV."""
    print("--- Fetching Historical Weather Data ---")
    end_date = date.today()
    start_date = end_date - timedelta(days=5 * 365)
    
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,temperature_2m_mean,apparent_temperature_max,apparent_temperature_min,precipitation_sum,rain_sum,snowfall_sum,precipitation_hours,wind_speed_10m_max,wind_gusts_10m_max,shortwave_radiation_sum,relative_humidity_2m_mean",
        "timezone": "auto"
    }
    
    try:
        response = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params)
        response.raise_for_status()
        data = response.json()
        df = pd.DataFrame(data['daily'])
        df.to_csv(filename, index=False)
        print(f"Successfully saved weather data to '{filename}'")
        return True
    except requests.exceptions.RequestException as e:
        print(f"Error fetching weather data: {e}")
        return False

def process_calendar_events(api_key, calendar_id, filename):
    """Fetches Google Calendar events for the last 3 years and saves them to a CSV."""
    print("\n--- Fetching Trail Status from Google Calendar ---")
    if api_key == "YOUR_API_KEY_HERE":
        print("ERROR: Please replace 'YOUR_API_KEY_HERE' with your actual Google API Key.")
        return False

    try:
        service = build('calendar', 'v3', developerKey=api_key)
        now = datetime.utcnow()
        time_min = (now - timedelta(days=5 * 365)).isoformat() + 'Z'
        time_max = now.isoformat() + 'Z'

        all_events = []
        page_token = None
        while True:
            events_result = service.events().list(
                calendarId=calendar_id, timeMin=time_min, timeMax=time_max,
                singleEvents=True, orderBy='startTime', pageToken=page_token
            ).execute()
            all_events.extend(events_result.get('items', []))
            page_token = events_result.get('nextPageToken')
            if not page_token:
                break
        
        processed_data = []
        for event in all_events:
            summary = event.get('summary', '').lower()
            status = 'Open' if 'open' in summary else 'Closed' if 'closed' in summary else 'Unknown'
            if status != 'Unknown':
                start = event['start'].get('date', event['start'].get('dateTime', ''))
                processed_data.append({'Date': start.split('T')[0], 'Status': status})

        if not processed_data:
            print("No 'open' or 'closed' events found.")
            return False

        df = pd.DataFrame(processed_data)
        df['Date'] = pd.to_datetime(df['Date'])
        df.sort_values(by='Date', inplace=True)
        df.drop_duplicates(subset='Date', keep='last', inplace=True)
        df.to_csv(filename, index=False)
        print(f"Found {len(df)} status updates and saved to '{filename}'")
        return True
    except HttpError as e:
        print(f"An error occurred with Google Calendar API: {e}")
        return False

if __name__ == "__main__":
    print("Starting data gathering process...")
    get_historical_weather(LOCATION_LATITUDE, LOCATION_LONGITUDE, LOCATION_NAME, WEATHER_DATA_FILE)
    process_calendar_events(GOOGLE_API_KEY, CALENDAR_ID, TRAIL_STATUS_FILE)
    print("\nData gathering complete.")
