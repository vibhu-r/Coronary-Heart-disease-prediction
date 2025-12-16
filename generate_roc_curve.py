import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

def generate_curve():
    """
    Loads the trained model, re-creates the preprocessing steps to avoid
    version conflicts, and plots the final AUC-ROC curve.
    """
    # --- 1. Define Paths and Check for Model File ---
    MODEL_PATH = 'stacking_ensemble_model.joblib'
    DATA_URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'

    # The script now only needs the model file to exist.
    if not os.path.exists(MODEL_PATH):
        print("CRITICAL ERROR: The model file 'stacking_ensemble_model.joblib' is missing.")
        print("Please run 'heart_disease_prediction.py' first to generate the model.")
        return

    print("Model file found. Loading assets and data...")
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"Error loading the model file: {e}")
        return

    # --- 2. Load and Prepare the Data ---
    column_names = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    df = pd.read_csv(DATA_URL, header=None, names=column_names, na_values='?')
    df['target'] = (df['target'] > 0).astype(int)
    imputer = SimpleImputer(strategy='mean')
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    
    X_orig = df_imputed.drop('target', axis=1)
    y = df_imputed['target']

    # --- 3. Re-create the Exact Same Data Splits and Preprocessing ---
    # We use the same random_state to ensure the splits are identical to training.
    X_train_orig, X_test_orig, y_train, y_test = train_test_split(X_orig, y, test_size=0.3, random_state=42)
    
    # Re-create and fit the preprocessors on the TRAINING data
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train_orig)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_poly)

    # NOW, transform the TEST data using the newly fitted preprocessors
    X_test_poly = poly.transform(X_test_orig)
    X_test_scaled = scaler.transform(X_test_poly)
    print("Preprocessing steps successfully re-created.")

    # --- 4. Generate Predictions and Calculate ROC Metrics ---
    print("Generating predictions and calculating ROC curve...")
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"Calculated AUC Score: {auc:.4f}")

    # --- 5. Plot the AUC-ROC Curve ---
    print("Plotting the curve...")
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {auc:.2f})')
    plt.plot([0, 1], [0, 1], color='grey', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()

if __name__ == '__main__':
    generate_curve()


