import pandas as pd
import numpy as np
import joblib
import optuna
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Base Models
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# Stacking Ensemble Model
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression

def load_and_prepare_data(url):
    """
    Loads the Cleveland Heart Disease dataset, handles missing values,
    and prepares the target variable.
    """
    column_names = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    df = pd.read_csv(url, header=None, names=column_names, na_values='?')
    df['target'] = (df['target'] > 0).astype(int)
    imputer = SimpleImputer(strategy='mean')
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    return df_imputed

def train_and_evaluate_models(df):
    """
    Evaluates base models, performs feature engineering, uses Optuna for
    tuning the stacking model, and provides a final comparison.
    """
    X_orig = df.drop('target', axis=1)
    y = df['target']
    
    # --- 1. Evaluate Individual Base Models (on original features) ---
    print("--- 1. Evaluating Individual Base Models ---")
    X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(X_orig, y, test_size=0.3, random_state=42)
    
    # Scale original features for base model evaluation
    scaler_orig = StandardScaler()
    X_train_orig_scaled = scaler_orig.fit_transform(X_train_orig)
    X_test_orig_scaled = scaler_orig.transform(X_test_orig)
    
    base_models = {
        "Random Forest": RandomForestClassifier(random_state=42),
        "SVM": SVC(random_state=42),
        "KNN": KNeighborsClassifier()
    }
    
    results = {}
    for name, model in base_models.items():
        model.fit(X_train_orig_scaled, y_train_orig)
        y_pred = model.predict(X_test_orig_scaled)
        accuracy = accuracy_score(y_test_orig, y_pred)
        results[name] = accuracy
        print(f"Accuracy of {name}: {accuracy:.4f}")

    # --- 2. Feature Engineering ---
    print("\n--- 2. Starting Feature Engineering ---")
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_poly = poly.fit_transform(X_orig)
    X_poly_df = pd.DataFrame(X_poly, columns=poly.get_feature_names_out(X_orig.columns))
    
    X_train, X_test, y_train, y_test = train_test_split(X_poly_df, y, test_size=0.3, random_state=42)
    
    scaler_poly = StandardScaler()
    X_train_scaled = scaler_poly.fit_transform(X_train)
    X_test_scaled = scaler_poly.transform(X_test)
    
    # --- 3. Optuna Tuning for Stacking Classifier ---
    def objective(trial):
        # Hyperparameter search space...
        rf_n_estimators = trial.suggest_int('rf_n_estimators', 50, 300)
        rf_max_depth = trial.suggest_int('rf_max_depth', 5, 30, log=True)
        svm_c = trial.suggest_float('svm_c', 0.1, 10.0, log=True)
        knn_n_neighbors = trial.suggest_int('knn_n_neighbors', 3, 11)
        meta_C = trial.suggest_float('meta_C', 0.1, 100.0, log=True)
        
        base_learners = [
            ('random_forest', RandomForestClassifier(n_estimators=rf_n_estimators, max_depth=rf_max_depth, random_state=42)),
            ('svm', SVC(C=svm_c, probability=True, random_state=42)),
            ('knn', KNeighborsClassifier(n_neighbors=knn_n_neighbors))
        ]
        meta_learner = LogisticRegression(C=meta_C, max_iter=1000)
        stacking_model = StackingClassifier(estimators=base_learners, final_estimator=meta_learner, cv=5)
        
        score = cross_val_score(stacking_model, X_train_scaled, y_train, n_jobs=-1, cv=5)
        return score.mean()

    print("\n--- 3. Starting Bayesian Optimization for Stacking Model ---")
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=75)

    # --- 4. Final Model Training and Evaluation ---
    print("\n--- 4. Evaluating Final Tuned Stacking Model ---")
    best_params = study.best_params
    final_base_learners = [
        ('random_forest', RandomForestClassifier(n_estimators=best_params['rf_n_estimators'], max_depth=best_params['rf_max_depth'], random_state=42)),
        ('svm', SVC(C=best_params['svm_c'], probability=True, random_state=42)),
        ('knn', KNeighborsClassifier(n_neighbors=best_params['knn_n_neighbors']))
    ]
    final_meta_learner = LogisticRegression(C=best_params['meta_C'], max_iter=1000)
    
    best_model = StackingClassifier(estimators=final_base_learners, final_estimator=final_meta_learner, cv=5)
    best_model.fit(X_train_scaled, y_train)
    
    y_pred_final = best_model.predict(X_test_scaled)
    final_accuracy = accuracy_score(y_test, y_pred_final)
    results["Tuned Stacking Model"] = final_accuracy
    
    print(f"\nFinal Accuracy of Tuned Stacking Model: {final_accuracy:.4f}")
    print(classification_report(y_test, y_pred_final))

    # --- 5. Final Comparison Chart ---
    print("\n--- 5. Final Model Comparison ---")
    plt.figure(figsize=(10, 6))
    sns.barplot(x=list(results.keys()), y=list(results.values()))
    plt.title('Comparison of Base Models vs. Final Tuned Stacking Model')
    plt.ylabel('Accuracy')
    plt.ylim(0.7, 1.0)
    for index, value in enumerate(results.values()):
        plt.text(index, value + 0.005, f"{value:.2f}", ha='center')
    plt.show()

    # Confusion Matrix for the best model
    cm = confusion_matrix(y_test, y_pred_final)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Disease', 'Heart Disease'], yticklabels=['No Disease', 'Heart Disease'])
    plt.title('Confusion Matrix: Final Tuned Stacking Model')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

    # --- 6. Save Final Assets ---
    print("\n--- 6. Saving Final Assets ---")
    joblib.dump(best_model, 'stacking_ensemble_model.joblib')
    joblib.dump(scaler_poly, 'scaler.joblib')
    joblib.dump(poly, 'poly_features.joblib')
    print("Assets saved successfully.")

# Main execution block
if __name__ == "__main__":
    DATA_URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'
    processed_data = load_and_prepare_data(DATA_URL)
    train_and_evaluate_models(processed_data)

