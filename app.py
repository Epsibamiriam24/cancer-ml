from flask import Flask, jsonify, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model, columns, and accuracy
model, acc = joblib.load('linear_model.pkl')  # store (model, accuracy) tuple in your training script
columns = joblib.load('columns.pkl')

@app.route('/')
def home():
    return "✅ Cancer Prediction Model API is running successfully!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON input
        data = request.get_json(force=True)
        df = pd.DataFrame([data])

        # Ensure all required columns exist
        for col in columns:
            if col not in df.columns:
                df[col] = 0.0

        df = df[columns]
        prediction = model.predict(df)[0]

        return jsonify({
            'Prediction': float(prediction),
            'Model Accuracy': round(acc, 2)
        })

    except Exception as e:
        return jsonify({'Error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
