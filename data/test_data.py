# train_alzheimer_model.py
"""
10/09/2025
df["MOCA"].fillna(moca_median, inplace=True)
📌 MOCA median: 30.0
✅ Train shape: (2662, 25), Test shape: (666, 25)

🔹 Training RandomForest...
RandomForest Accuracy: 0.9520
              precision    recall  f1-score   support

           0       0.97      0.95      0.96       353
           1       0.93      0.95      0.94       251
           2       0.98      0.97      0.98        62

    accuracy                           0.95       666
   macro avg       0.96      0.96      0.96       666
weighted avg       0.95      0.95      0.95       666


🔹 Training LogisticRegression...
LogisticRegression Accuracy: 0.9039
              precision    recall  f1-score   support

           0       0.94      0.96      0.95       353
           1       0.92      0.82      0.86       251
           2       0.72      0.95      0.82        62

    accuracy                           0.90       666
   macro avg       0.86      0.91      0.88       666
weighted avg       0.91      0.90      0.90       666


🔹 Training XGBoost...
XGBoost Accuracy: 0.9444
              precision    recall  f1-score   support

           0       0.96      0.94      0.95       353
           1       0.92      0.94      0.93       251
           2       0.95      0.98      0.97        62

    accuracy                           0.94       666
   macro avg       0.94      0.95      0.95       666
weighted avg       0.94      0.94      0.94       666


✅ Best model (RandomForest) saved as 'alz_model.joblib'
✅ Preprocessor saved as 'scaler_encoder.pkl'
"""
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# -----------------------------
# 1. Load raw dataset
# -----------------------------
INPUT_FILE = "data_M1_with_age.csv"

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"{INPUT_FILE} not found!")

df = pd.read_csv(INPUT_FILE)
print(f"📄 Loaded {INPUT_FILE}, shape: {df.shape}")

# -----------------------------
# 2. Drop unnecessary columns
# -----------------------------
columns_to_drop = ["RID", "PTDOB", "PTDOBYY", "VISDATE", "PTETHCAT"]  # keep race
df.drop(columns=columns_to_drop, inplace=True, errors="ignore")

# -----------------------------
# 3. Handle missing MOCA
# -----------------------------
moca_median = df["MOCA"].median()
df["MOCA"].fillna(moca_median, inplace=True)
print(f"📌 MOCA median: {moca_median}")

# Save median for use in app
with open("moca_median.json", "w") as f:
    json.dump({"moca_median": moca_median}, f)
# -----------------------------
# 4. Rename columns to match schema
# -----------------------------
df.rename(columns={
    "PTEDUCAT": "education_years",
    "PTGENDER": "gender",
    "AGE": "age",
    "ADAS13": "adas13_score",
    "CDSUM": "cdr_sum",
    "FAQTOTAL": "faq_total",
    "MOCA": "moca_score",
    "DIAGNOSIS": "diagnosis",
    "PTRACCAT": "race"
}, inplace=True)

# Map gender numeric to string
df["gender"] = df["gender"].map({1: "male", 2: "female"})

# -----------------------------
# 5. Define Features & Target
# -----------------------------
feature_cols = ["age", "education_years", "moca_score", "adas13_score", "cdr_sum", "faq_total", "gender", "race"]
X = df[feature_cols]
y = df["diagnosis"]

# -----------------------------
# 6. Train/Test Split
# -----------------------------
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"✅ Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# -----------------------------
# 7. Preprocessing Pipeline
# -----------------------------


numeric_features = ["age", "education_years", "moca_score", "adas13_score", "cdr_sum", "faq_total"]
categorical_features = ["gender", "race"]

numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)


X_train_processed = preprocessor.fit_transform(X_train)

# Optional: Convert to DataFrame for easy inspection
# Get feature names after transformation
numeric_feature_names = numeric_features
categorical_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)

all_feature_names = list(numeric_feature_names) + list(categorical_feature_names)

# Create DataFrame
X_train_processed_df = pd.DataFrame(X_train_processed, columns=all_feature_names, index=X_train.index)

# Show first few rows
print("\n🔍 Transformed training data (first 5 rows):")
print(X_train_processed_df.head())
print(f"\n✅ Transformed shape: {X_train_processed_df.shape}")
output_columns = preprocessor.get_feature_names_out()
print(output_columns)