# train_and_save.py
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

print("--- Starting Data Loading and Feature Engineering ---")

# --- 1. Data Preparation (Feature Engineering) ---
file_name = "Utility_consumption (1).csv"
df = pd.read_csv(file_name)
df['Datetime'] = pd.to_datetime(df['Datetime'], format='mixed')
df = df.set_index('Datetime')
load_cols = ['F1_132KV_PowerConsumption', 'F2_132KV_PowerConsumption', 'F3_132KV_PowerConsumption']
df['Total_Demand_MW'] = df[load_cols].sum(axis=1)

# Reindex and Interpolate
full_year_range = pd.date_range(start=df.index.min(), end='2017-12-31 23:50:00', freq='10T')
df = df.reindex(full_year_range)
df['Total_Demand_MW'] = df['Total_Demand_MW'].interpolate(method='time')
weather_cols = ['Temperature', 'Humidity', 'WindSpeed']
df[weather_cols] = df[weather_cols].interpolate(method='time')

# Create Features
df['Load_Lag_144'] = df['Total_Demand_MW'].shift(144)
df['Hour'] = df.index.hour
df['DayOfWeek'] = df.index.dayofweek
df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24)

# Simplified Holiday Proxy (manual for India 2017)
national_holidays_2017 = [
    pd.to_datetime('2017-01-26'), pd.to_datetime('2017-08-15'), pd.to_datetime('2017-10-02')
]
df['IsHoliday'] = (df.index.normalize().isin(national_holidays_2017)).astype(int)

# Final Cleanup
df_features = df.dropna(subset=['Load_Lag_144']).copy()
TARGET = 'Total_Demand_MW'
FEATURES = [
    'Load_Lag_144', 'Temperature', 'Humidity', 'WindSpeed', 'Hour_sin', 'Hour_cos', 'DayOfWeek', 'IsHoliday'
]
df_final = df_features[[TARGET] + FEATURES]

# Save the feature file (Required by the predict.py script)
df_final.to_csv('utility_consumption_features.csv')
print("Successfully created 'utility_consumption_features.csv'")

# --- 2. Model Training and Saving ---
X = df_final[FEATURES]
y = df_final[TARGET]

# Split Data (Last 15 days for testing)
TEST_SIZE = 15 * 144
X_train = X.iloc[:-TEST_SIZE]
y_train = y.iloc[:-TEST_SIZE]

print(f"Training model on {len(X_train)} blocks of data...")

# Initialize and Train the RandomForest Model
# We are using a simplified model here for speed
rf_model = RandomForestRegressor(n_estimators=10, max_depth=10, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

# Save the Trained Model Artifact
with open('forecaster.pkl', 'wb') as f:
    pickle.dump(rf_model, f)

print("Successfully created 'forecaster.pkl'")
print("--- Python Phase Complete. You should now have both files in your root directory. ---")