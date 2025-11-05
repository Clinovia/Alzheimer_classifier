# train_alzheimer_model.py

"""
🧠 Clinovia Alzheimer Classifier (Research Use Only)
Clinovia’s Alzheimer Classifier leverages multimodal clinical and cognitive data to estimate the likelihood of cognitive impairment progression.
The model was trained and validated using data derived from the Alzheimer’s Disease Neuroimaging Initiative (ADNI), a globally recognized longitudinal dataset.
Input features include:
Cognitive assessments (MOCA, ADAS13)
Functional performance (FAQTOTAL)
Clinical summaries (CDSUM)
Demographic and educational information (age, gender, education, race)
Model performance:
📌 MOCA median: 30.0
✅ Train shape: (2615, 8), Test shape: (654, 8)

🔹 Training RandomForest...
RandomForest Accuracy: 0.9312
              precision    recall  f1-score   support

           0       0.96      0.96      0.96       346
           1       0.89      0.94      0.91       248
           2       0.96      0.77      0.85        60

    accuracy                           0.93       654
   macro avg       0.94      0.89      0.91       654
weighted avg       0.93      0.93      0.93       654


🔹 Training LogisticRegression...
LogisticRegression Accuracy: 0.8899
              precision    recall  f1-score   support

           0       0.94      0.95      0.94       346
           1       0.89      0.81      0.85       248
           2       0.67      0.88      0.76        60

    accuracy                           0.89       654
   macro avg       0.83      0.88      0.85       654
weighted avg       0.90      0.89      0.89       654


🔹 Training XGBoost...
XGBoost Accuracy: 0.9251
              precision    recall  f1-score   support

           0       0.95      0.95      0.95       346
           1       0.89      0.92      0.90       248
           2       0.92      0.82      0.87        60

    accuracy                           0.93       654
   macro avg       0.92      0.89      0.91       654
weighted avg       0.93      0.93      0.92       654


✅ Best model (RandomForest) saved as 'alz_model.joblib'
✅ Preprocessor saved as 'scaler_encoder.pkl'
Confusion Matrix:
 [[328  18   0]
 [ 16 228   4]
 [  0  11  49]]
Class 0 → Sensitivity: 0.948, Specificity: 0.948
Class 1 → Sensitivity: 0.919, Specificity: 0.929
Class 2 → Sensitivity: 0.817, Specificity: 0.993
AUC: 0.982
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
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, classification_report
import joblib
import os


# -----------------------------
# 1. Load raw dataset
# -----------------------------
INPUT_FILE = "data/alz_data_seven_races.csv"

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


# -----------------------------
# 8. Train models
# -----------------------------
models = {
    "RandomForest": RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    ),
    "LogisticRegression": LogisticRegression(
        max_iter=1000, random_state=42, class_weight="balanced"
    ),
    "XGBoost": XGBClassifier(
        eval_metric="mlogloss", random_state=42
    )
}

best_model = None
best_acc = 0
best_model_name = None

for name, model in models.items():
    print(f"\n🔹 Training {name}...")
    clf = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    if acc > best_acc:
        best_acc = acc
        best_model = clf
        best_model_name = name

# -----------------------------
# 9. Save best model & preprocessor
# -----------------------------
if best_model:
    joblib.dump(best_model, "alz_model.joblib")
    joblib.dump(preprocessor, "scaler_encoder.pkl")
    print(f"\n✅ Best model ({best_model_name}) saved as 'alz_model.joblib'")
    print(f"✅ Preprocessor saved as 'scaler_encoder.pkl'")
else:
    raise RuntimeError("❌ No model trained successfully")

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# Sensitivity (Recall for positive class) and Specificity
# This example assumes binary classification (adjust for multiclass)
num_classes = cm.shape[0]
sensitivity = []
specificity = []

for i in range(num_classes):
    TP = cm[i, i]
    FN = cm[i, :].sum() - TP
    FP = cm[:, i].sum() - TP
    TN = cm.sum() - (TP + FP + FN)
    
    sens = TP / (TP + FN) if (TP + FN) > 0 else 0
    spec = TN / (TN + FP) if (TN + FP) > 0 else 0
    
    sensitivity.append(sens)
    specificity.append(spec)

for i in range(num_classes):
    print(f"Class {i} → Sensitivity: {sensitivity[i]:.3f}, Specificity: {specificity[i]:.3f}")


# AUC (for multi-class)
try:
    y_proba = clf.predict_proba(X_test)
    auc = roc_auc_score(y_test, y_proba, multi_class='ovr')
    print(f"AUC: {auc:.3f}")
except Exception as e:
    print(f"AUC not available: {e}")
