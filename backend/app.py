from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

# Load model and encoder
model = joblib.load('../model/xgboost_model.pkl')
label_encoder = joblib.load('../model/label_encoder.pkl')

@app.route('/')
def home():
    return 'Crop Recommendation API is Running ✅'

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    try:
        features = [
            float(data['N']),
            float(data['P']),
            float(data['K']),
            float(data['temperature']),
            float(data['humidity']),
            float(data['ph']),
            float(data['rainfall'])
        ]
        prediction = model.predict([features])
        predicted_crop = label_encoder.inverse_transform(prediction)[0]

        return jsonify({'crop': predicted_crop})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
