# Load the saved model
import numpy as np
import pandas as pd
import joblib
 
new_df = pd.DataFrame({
    "MedInc":     [5.036],
    "HouseAge":   [45.000],
    "AveRooms":   [4.871],
    "AveBedrms":  [0.957],
    "Population": [883.000],
    "AveOccup":   [2.380],
    "Latitude":   [34.000],
    "Longitude":  [-118.420],
})

loaded_model = joblib.load(
    "house_price_reg_model.pkl" 
)

# Guarantee the exact training order
new_df = new_df[loaded_model.feature_names_in_]

# Test loaded model
loaded_prediction = loaded_model.predict(
    new_df
)

price = loaded_prediction[0] * 100_000
print(f"House Price Prediction: ${price:,.2f}")