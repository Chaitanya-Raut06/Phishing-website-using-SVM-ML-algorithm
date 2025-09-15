# main.py
import pandas as pd
import joblib
from urllib.parse import urlparse
import re

# ---- CONFIG ----
MODEL_FILE = "svm_phishing_model.pkl"
SCALER_FILE = "scaler.pkl"
TRAIN_CSV = r"data/Phishing_Legitimate_full.csv"  # To get feature column order

# 1. Load trained model and scaler
svm_model = joblib.load(MODEL_FILE)
scaler = joblib.load(SCALER_FILE)

# 2. Load training CSV just to get feature columns
df_train = pd.read_csv(TRAIN_CSV)
feature_columns = df_train.drop("CLASS_LABEL", axis=1).columns  # Ensure correct order

# 3. Function to extract features from URL
def extract_features(url):
    """
    Extracts features for the trained SVM model.
    For simplicity, this is a minimal example; you should extend
    to match exactly the 49 features used in training.
    """
    features = []
    parsed = urlparse(url)

    # Example features (extend as per your dataset)
    features.append(url.count('.'))                   # NumDots
    features.append(url.count('/'))                   # PathLevel
    features.append(len(url))                         # UrlLength
    features.append(1 if '@' in url else 0)          # AtSymbol
    features.append(1 if '-' in url else 0)          # NumDash
    features.append(1 if parsed.scheme != "https" else 0)  # NoHttps
    features.append(1 if re.search(r'\d', url) else 0)     # NumNumericChars

    # Fill remaining features with zeros to match training columns
    remaining = len(feature_columns) - len(features)
    features.extend([0]*remaining)

    return features

# 4. Main loop to take URL input
while True:
    url = input("Enter a URL to check (or 'exit' to quit): ").strip()
    if url.lower() == 'exit':
        break
    try:
        # Extract features and create DataFrame
        features = extract_features(url)
        df_features = pd.DataFrame([features], columns=feature_columns)

        # Scale features
        df_scaled = scaler.transform(df_features)

        # Predict
        pred = svm_model.predict(df_scaled)[0]
        prob = svm_model.predict_proba(df_scaled)[0][pred] * 100
        label = "Phishing" if pred != 1 else "Legitimate"

        print(f"URL: {url}")
        print(f"Prediction: {label} ({prob:.2f}% confidence)\n")

    except Exception as e:
        print(f"Error processing URL: {e}\n")





