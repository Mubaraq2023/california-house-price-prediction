from flask import Flask, request, jsonify, render_template
import joblib
import pickle
import pandas as pd

app = Flask(__name__)

# Load the trained model
with open("house_price_reg_model.pkl", "rb") as f:
    model = joblib.load(f)

@app.route("/")
def home():
    return render_template("frontend.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get the input values from the form
    input_values = {}
    for key in request.form:
        input_values[key] = float(request.form[key])

    # Create a DataFrame from the input values
    df = pd.DataFrame([input_values])

    # Make a prediction
    prediction = model.predict(df)[0]
   
    

    # Render the result template with the prediction and previous values
    return render_template("result.html", prediction=prediction, previous_values=input_values)

if __name__ == "__main__":
    app.run(debug=True)
