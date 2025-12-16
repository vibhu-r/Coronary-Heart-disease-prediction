from flask import Flask, request, render_template
import joblib
import pandas as pd
import numpy as np
import os
import traceback

app = Flask(__name__)

# --- Paths for model, scaler, and polynomial features ---
MODEL_PATH = 'stacking_ensemble_model.joblib'
SCALER_PATH = 'scaler.joblib'
POLY_PATH = 'poly_features.joblib'

model = None
scaler = None
poly = None

# --- Load model, scaler, and poly safely ---
if all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, POLY_PATH]):
    print("✅ Model, Scaler, and Polynomial transformer found. Loading...")
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        poly = joblib.load(POLY_PATH)
        print("✅ All files loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading files: {e}")
else:
    print("❌ Missing one or more required files (model, scaler, poly).")
    print("Run 'heart_disease_prediction.py' to regenerate them.")

# --- Define base feature names ---
feature_names = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]


@app.route('/')
def home():
    """Render the home page."""
    if model is None or scaler is None or poly is None:
        return render_template('index.html',
                               error_text="Model files missing. Please train and try again.",
                               form_values={})
    return render_template('index.html', form_values={})


@app.route('/predict', methods=['POST'])
def predict():
    """Handle form submission and predict."""
    if model is None or scaler is None or poly is None:
        return render_template('index.html',
                               error_text="Cannot predict because model files are missing.",
                               form_values={})

    try:
        # --- Step 1: Collect form inputs ---
        input_features = []
        for name in feature_names:
            value = request.form.get(name)
            if not value:
                return render_template('index.html',
                                       error_text=f"Missing value for field: '{name}'",
                                       form_values=request.form)
            input_features.append(float(value))

        # --- Step 2: Create DataFrame ---
        features_df = pd.DataFrame([input_features], columns=feature_names)
        print("\n--- Raw Input ---")
        print(features_df)
        print("-----------------\n")

        # --- Step 3: Apply polynomial transformation (just like training) ---
        features_poly = poly.transform(features_df)

        # --- Step 4: Scale features ---
        scaled_features = scaler.transform(features_poly)

        # --- Step 5: Predict ---
        prediction_val = model.predict(scaled_features)
        prediction_proba = model.predict_proba(scaled_features)

        if prediction_val[0] == 1:
            result_text = "Heart Disease is likely to be present."
            confidence = prediction_proba[0][1]
        else:
            result_text = "Heart Disease is not likely to be present."
            confidence = prediction_proba[0][0]

        return render_template('index.html',
                               prediction_text=result_text,
                               probability_text=f'Confidence: {confidence * 100:.2f}%',
                               form_values=request.form)

    except Exception as e:
        print("\n--- ERROR OCCURRED ---")
        print(f"Type: {type(e).__name__}")
        print(f"Details: {e}")
        traceback.print_exc()
        print("----------------------\n")

        return render_template('index.html',
                               error_text="An unexpected error occurred. Check terminal for details.",
                               form_values=request.form)


if __name__ == '__main__':
    app.run(debug=True, port=5001)
