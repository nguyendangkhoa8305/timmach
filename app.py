"""
Flask Web Application for Heart Disease Prediction
"""

from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = 'models/best_model.pkl'
model = None

def load_model():
    """Load the trained model"""
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("Model loaded successfully")
        return True
    else:
        print(f"Model not found at {MODEL_PATH}")
        return False

def prepare_input_data(patient_data):
    """
    Prepare input data for prediction
    """
    # Convert to DataFrame
    df = pd.DataFrame([patient_data])

    # Remove name if present
    if 'name' in df.columns:
        df = df.drop('name', axis=1)

    # Scale the features (same as training)
    columns_to_scale = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

    # Initialize scaler and fit on the data
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[columns_to_scale])

    return scaled_features

def make_prediction(scaled_features):
    """
    Make prediction using the trained model
    """
    if model is None:
        return None, None

    prediction = model.predict(scaled_features)

    # Try to get probabilities
    try:
        prediction_proba = model.predict_proba(scaled_features)
    except AttributeError:
        # For models without predict_proba (like VotingClassifier with hard voting)
        prediction_proba = np.zeros((len(prediction), 2))
        prediction_proba[:, prediction[0]] = 1.0
        prediction_proba[:, 1 - prediction[0]] = 0.0

    return prediction[0], prediction_proba[0]

@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint"""
    try:
        # Get data from form
        patient_data = {
            'age': int(request.form['age']),
            'sex': int(request.form['sex']),
            'cp': int(request.form['cp']),
            'trestbps': int(request.form['trestbps']),
            'chol': int(request.form['chol']),
            'fbs': int(request.form['fbs']),
            'restecg': int(request.form['restecg']),
            'thalach': int(request.form['thalach']),
            'exang': int(request.form['exang']),
            'oldpeak': float(request.form['oldpeak']),
            'slope': int(request.form['slope']),
            'ca': int(request.form['ca']),
            'thal': int(request.form['thal'])
        }

        # Prepare input data
        scaled_features = prepare_input_data(patient_data)

        # Make prediction
        prediction, probabilities = make_prediction(scaled_features)

        if prediction is None:
            return jsonify({'error': 'Model not loaded'}), 500

        # Interpret result
        result = "HEART DISEASE DETECTED" if prediction == 1 else "NO HEART DISEASE"
        confidence = probabilities[1] * 100 if prediction == 1 else probabilities[0] * 100

        return jsonify({
            'prediction': result,
            'confidence': round(confidence, 2),
            'probability_disease': round(probabilities[1] * 100, 2),
            'probability_no_disease': round(probabilities[0] * 100, 2)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for prediction"""
    try:
        data = request.get_json()

        # Validate required fields
        required_fields = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                          'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400

        # Convert to appropriate types
        patient_data = {}
        for field in required_fields:
            if field == 'oldpeak':
                patient_data[field] = float(data[field])
            else:
                patient_data[field] = int(data[field])

        # Prepare input data
        scaled_features = prepare_input_data(patient_data)

        # Make prediction
        prediction, probabilities = make_prediction(scaled_features)

        if prediction is None:
            return jsonify({'error': 'Model not loaded'}), 500

        # Interpret result
        result = "HEART DISEASE DETECTED" if prediction == 1 else "NO HEART DISEASE"
        confidence = probabilities[1] * 100 if prediction == 1 else probabilities[0] * 100

        return jsonify({
            'prediction': result,
            'confidence': round(confidence, 2),
            'probability_disease': round(probabilities[1] * 100, 2),
            'probability_no_disease': round(probabilities[0] * 100, 2),
            'input_data': patient_data
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    if load_model():
        print("Starting Flask web application...")
        print("Open your browser and go to: http://localhost:5000")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Please run main.py first to train and save the model.")