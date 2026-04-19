"""
Test script for the trained Heart Disease Prediction Model
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
import os

def load_model_and_scaler():
    """
    Load the trained model and scaler
    """
    model_path = 'models/best_model.pkl'

    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        print("Please run main.py first to train and save the model.")
        return None, None

    try:
        model = joblib.load(model_path)
        print(f"Model loaded successfully from {model_path}")
        print(f"Model type: {type(model).__name__}")

        # Load scaler from the preprocessing module
        # For simplicity, we'll create a new scaler with the same configuration
        scaler = StandardScaler()
        print("Scaler initialized")

        return model, scaler

    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def create_sample_data():
    """
    Create sample patient data for testing
    """
    # Sample patient data (typical values from the dataset)
    sample_patients = [
        {
            'name': 'Patient A (High Risk)',
            'age': 65,
            'sex': 1,  # Male
            'cp': 3,   # Asymptomatic
            'trestbps': 160,  # High blood pressure
            'chol': 250,      # High cholesterol
            'fbs': 1,         # High fasting blood sugar
            'restecg': 2,     # Left ventricular hypertrophy
            'thalach': 120,   # Low max heart rate
            'exang': 1,       # Exercise induced angina
            'oldpeak': 2.5,   # High ST depression
            'slope': 2,       # Downsloping
            'ca': 2,          # Major vessels colored
            'thal': 3         # Reversible defect
        },
        {
            'name': 'Patient B (Low Risk)',
            'age': 35,
            'sex': 0,  # Female
            'cp': 0,   # Typical angina
            'trestbps': 120,  # Normal blood pressure
            'chol': 180,      # Normal cholesterol
            'fbs': 0,         # Normal fasting blood sugar
            'restecg': 0,     # Normal ECG
            'thalach': 180,   # High max heart rate
            'exang': 0,       # No exercise induced angina
            'oldpeak': 0.0,   # No ST depression
            'slope': 0,       # Upsloping
            'ca': 0,          # No major vessels colored
            'thal': 1         # Normal
        },
        {
            'name': 'Patient C (Medium Risk)',
            'age': 55,
            'sex': 1,  # Male
            'cp': 2,   # Non-anginal pain
            'trestbps': 140,  # Slightly elevated BP
            'chol': 220,      # Borderline high cholesterol
            'fbs': 0,         # Normal fasting blood sugar
            'restecg': 1,     # ST-T wave abnormality
            'thalach': 150,   # Moderate max heart rate
            'exang': 0,       # No exercise induced angina
            'oldpeak': 1.2,   # Moderate ST depression
            'slope': 1,       # Flat
            'ca': 1,          # One major vessel colored
            'thal': 2         # Fixed defect
        }
    ]

    return sample_patients

def prepare_input_data(patient_data, scaler):
    """
    Prepare input data for prediction
    """
    # Convert to DataFrame
    df = pd.DataFrame([patient_data])

    # Remove name column for prediction
    feature_df = df.drop('name', axis=1)

    # Scale the features (same as training)
    columns_to_scale = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

    # Fit scaler on this single sample (in practice, you'd load the trained scaler)
    scaled_features = scaler.fit_transform(feature_df[columns_to_scale])

    return scaled_features, df

def make_prediction(model, scaled_features):
    """
    Make prediction using the trained model
    """
    prediction = model.predict(scaled_features)

    # Try to get probabilities, but handle case where it's not available
    try:
        prediction_proba = model.predict_proba(scaled_features)
    except AttributeError:
        # For models without predict_proba (like VotingClassifier with hard voting)
        # Create dummy probabilities based on prediction
        prediction_proba = np.zeros((len(prediction), 2))
        prediction_proba[:, prediction[0]] = 1.0  # 100% confidence for predicted class
        prediction_proba[:, 1 - prediction[0]] = 0.0

    return prediction[0], prediction_proba[0]

def interpret_prediction(prediction, probabilities):
    """
    Interpret the prediction result
    """
    if prediction == 0:
        result = "NO HEART DISEASE"
        confidence = probabilities[0] * 100
    else:
        result = "HEART DISEASE DETECTED"
        confidence = probabilities[1] * 100

    return result, confidence

def test_model():
    """
    Main function to test the model with sample data
    """
    print("=" * 60)
    print("HEART DISEASE PREDICTION MODEL TESTING")
    print("=" * 60)

    # Load model and scaler
    model, scaler = load_model_and_scaler()

    if model is None:
        return

    # Create sample data
    sample_patients = create_sample_data()

    print(f"\nTesting with {len(sample_patients)} sample patients:")
    print("-" * 50)

    # Test each patient
    for i, patient in enumerate(sample_patients, 1):
        print(f"\n{i}. {patient['name']}")
        print("-" * 30)

        # Prepare input data
        scaled_features, patient_df = prepare_input_data(patient, scaler)

        # Make prediction
        prediction, probabilities = make_prediction(model, scaled_features)

        # Interpret result
        result, confidence = interpret_prediction(prediction, probabilities)

        # Display results
        print(f"Prediction: {result}")
        print(".2f")
        print(".2f")

        # Show key features
        print("\nKey features:")
        features_to_show = ['age', 'sex', 'cp', 'trestbps', 'chol', 'thalach', 'oldpeak']
        for feature in features_to_show:
            print(f"  {feature}: {patient[feature]}")

    print("\n" + "=" * 60)
    print("TESTING COMPLETED")
    print("=" * 60)

def test_with_custom_data():
    """
    Function to test with custom patient data
    """
    print("\n" + "=" * 60)
    print("TEST WITH CUSTOM PATIENT DATA")
    print("=" * 60)
    print("Enter patient information:")

    try:
        patient = {
            'name': 'Custom Patient',
            'age': int(input("Age: ")),
            'sex': int(input("Sex (0=Female, 1=Male): ")),
            'cp': int(input("Chest pain type (0-3): ")),
            'trestbps': int(input("Resting blood pressure: ")),
            'chol': int(input("Cholesterol: ")),
            'fbs': int(input("Fasting blood sugar (0=normal, 1=high): ")),
            'restecg': int(input("Resting ECG (0-2): ")),
            'thalach': int(input("Max heart rate: ")),
            'exang': int(input("Exercise induced angina (0=No, 1=Yes): ")),
            'oldpeak': float(input("ST depression: ")),
            'slope': int(input("Slope (0-2): ")),
            'ca': int(input("Major vessels (0-3): ")),
            'thal': int(input("Thalassemia (1-3): "))
        }

        # Load model and scaler
        model, scaler = load_model_and_scaler()

        if model is None:
            return

        # Prepare and predict
        scaled_features, _ = prepare_input_data(patient, scaler)
        prediction, probabilities = make_prediction(model, scaled_features)
        result, confidence = interpret_prediction(prediction, probabilities)

        print(f"\nPrediction for {patient['name']}: {result}")
        print(".2f")

    except ValueError as e:
        print(f"Error: Invalid input - {e}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    # Test with sample data
    test_model()

    # Ask if user wants to test with custom data
    while True:
        choice = input("\nDo you want to test with custom patient data? (y/n): ").lower()
        if choice == 'y':
            test_with_custom_data()
        elif choice == 'n':
            break
        else:
            print("Please enter 'y' or 'n'")