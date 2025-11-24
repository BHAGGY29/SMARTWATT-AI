import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/modelA.pkl")

# Example input must match training features
example_input = pd.DataFrame({
    "hour": [14],   # e.g., 2 PM
    "day": [15],    # day of month
    "month": [11]   # November
})

# Predict
predicted_bill = model.predict(example_input)
print("Predicted electricity usage (kW):", predicted_bill[0])
