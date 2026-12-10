import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# Define constants
DATA_PATH = 'ckd.csv'
MODEL_PATH = 'models/model.pkl'

def train_model():
    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)

    # Replace '?' with NaN
    df.replace('?', np.nan, inplace=True)

    # Columns to use (subset for simplicity/demonstration, or use all if possible)
    # We will try to use all, but we need to handle types.
    # Let's clean the numeric columns that might be read as objects due to '?'
    numeric_cols = ['age', 'bp', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop rows with too many missing values or impute
    # For this robust script, let's drop rows with missing values for simplicity of the tutorial
    # or fill with mode/mean. Let's fill with mean/mode to keep data.
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].mean())

    # Encoding categorical variables manually or with LabelEncoder
    # We need to save the mappings if we use LabelEncoder, or use robust OneHotEncoding.
    # For simplicity and 'inference' ease without complex pipelines in this task:
    # We will map standard text values to numbers manually where possible or use pd.get_dummies
    # However, get_dummies requires alignment during inference.
    # Let's use a simpler approach: Label Encoding and saving the encoders? 
    # Or just mapping 'normal'/'abnormal', 'present'/'notpresent', 'yes'/'no'
    
    mappings = {
        'rbc': {'normal': 1, 'abnormal': 0},
        'pc': {'normal': 1, 'abnormal': 0},
        'pcc': {'present': 1, 'notpresent': 0},
        'ba': {'present': 1, 'notpresent': 0},
        'htn': {'yes': 1, 'no': 0},
        'dm': {'yes': 1, 'no': 0, '\tyes': 1, ' yes': 1}, # simple cleanup
        'cad': {'yes': 1, 'no': 0, '\tno': 0},
        'appet': {'good': 1, 'poor': 0},
        'pe': {'yes': 1, 'no': 0},
        'ane': {'yes': 1, 'no': 0},
        'classification': {'ckd': 1, 'notckd': 0, 'ckd\t': 1}
    }

    # Apply mappings
    for col, mapping in mappings.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
            # Fill any new NaNs created by mapping (unseen values) with 0 or mode
            df[col] = df[col].fillna(0)

    # Feature selection
    # We'll use all columns except classification as features
    X = df.drop('classification', axis=1)
    y = df['classification']

    # Ensure all data is numeric now
    # Check for any remaining object columns (e.g. 'sg', 'al', 'su' might be read as object if they had '?')
    # They should be numeric, let's force them
    remaining_cols = ['sg', 'al', 'su']
    for col in remaining_cols:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)  # simple imputation

    print("Data processed. Features shape:", X.shape)
    print("Features:", list(X.columns))

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.2f}")
    print(classification_report(y_test, y_pred))

    # Save model and feature names
    # We save feature names to verify input order during inference
    model_data = {
        'model': model,
        'feature_names': list(X.columns),
        'mappings': mappings
    }

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"Model saved to {MODEL_PATH}")

if __name__ == '__main__':
    train_model()
