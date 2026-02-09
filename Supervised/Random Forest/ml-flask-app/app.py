# app.py
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load the saved model
model = joblib.load("model/best_model.pkl")

@app.route("/")
def home():
    return "Welcome to the ML Flask App!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    features = data.get("features")
    
    if not features:
        return jsonify({"error": "No features provided"}), 400

    prediction = model.predict([features])
    return jsonify({"prediction": int(prediction[0])})

if __name__ == '__main__':
    app.run(debug=True)
