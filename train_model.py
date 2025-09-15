# train_phishing_svm_final.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# ---- CONFIG ----
CSV_FILE = r"data/Phishing_Legitimate_full.csv"  # <-- full path to your CSV
LABEL_COLUMN = "CLASS_LABEL"  # <-- Correct target column in your dataset

# 1. Check if CSV exists
if not os.path.exists(CSV_FILE):
    raise FileNotFoundError(f"CSV file '{CSV_FILE}' not found!")

# 2. Load dataset
df = pd.read_csv(CSV_FILE)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# 3. Check if dataset is empty
if df.empty:
    raise ValueError("CSV file is empty or could not be read!")

# 4. Check if label column exists
if LABEL_COLUMN not in df.columns:
    raise ValueError(f"Label column '{LABEL_COLUMN}' not found in CSV. Available columns: {list(df.columns)}")

# 5. Separate features and label
X = df.drop(LABEL_COLUMN, axis=1)
y = df[LABEL_COLUMN]

# 6. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=43, stratify=y
)

# 7. Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 8. Train SVM model 
svm_model = SVC(kernel='linear', C=1.0, probability=True, random_state=43)
svm_model.fit(X_train_scaled, y_train)

# 9. Evaluate model
y_pred = svm_model.predict(X_test_scaled)
print("=== Model Evaluation ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 10. Save model and scaler
joblib.dump(svm_model, "svm_phishing_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\nModel and scaler saved as 'svm_phishing_model.pkl' and 'scaler.pkl'")
