import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
import numpy as np

def train_model_A():
    # Load dataset
    df = pd.read_csv(
        "data/synthetic/bill_data.txt",
        sep=';',
        parse_dates={'Datetime': ['Date', 'Time']},
        dayfirst=True,
        low_memory=False
    )

    # Replace '?' with NaN and convert numeric columns to float
    numeric_cols = df.columns.drop('Datetime')
    df[numeric_cols] = df[numeric_cols].replace('?', np.nan).astype(float)

    # Fill missing values
    df = df.ffill()

    # Extract features
    df['hour'] = df['Datetime'].dt.hour
    df['day'] = df['Datetime'].dt.day
    df['month'] = df['Datetime'].dt.month

    # Features and target
    feature_cols = ['hour', 'day', 'month']
    X = df[feature_cols]
    y = df['Global_active_power']  # target

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = RandomForestRegressor(n_estimators=200)
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, "models/modelA.pkl")
    print("Model A trained successfully!")

if __name__ == "__main__":
    train_model_A()
