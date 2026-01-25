import os
from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load('model/wine_cultivar_model.pkl')
scaler = joblib.load('model/scaler.pkl')

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            # Collect features from form
            features = [
                float(request.form['alcohol']),
                float(request.form['malic_acid']),
                float(request.form['ash']),
                float(request.form['alcalinity_of_ash']),
                float(request.form['flavanoids']),
                float(request.form['color_intensity'])
            ]

            # Scale features
            features_scaled = scaler.transform([features])

            # Make prediction
            pred_class = model.predict(features_scaled)[0]
            prediction = f'Predicted Wine Cultivar: {pred_class + 1}'  # +1 to match typical 1/2/3 labels
        except ValueError:
            prediction = "Invalid input! Please enter valid numbers."
    
    return render_template('index.html', prediction=prediction)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

