# train_alzheimer_model.py

import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
import joblib
import os

# -----------------------------
# 1. Load raw dataset
# -----------------------------
INPUT_FILE = "alz_data.csv"

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"{INPUT_FILE} not found!")

df = pd.read_csv(INPUT_FILE)
print(f"📄 Loaded {INPUT_FILE}, shape: {df.shape}")

# -----------------------------
# 2. Drop unnecessary columns
# -----------------------------
columns_to_drop = ["RID", "PTDOB", "PTDOBYY", "VISDATE", "PTETHCAT"]  # keep race
df.drop(columns=columns_to_drop, inplace=True, errors="ignore")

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

# Fit the preprocessor to your data
preprocessor.fit(X)

# Transform the data
X_transformed = preprocessor.transform(X)

# Get the new column names after one-hot encoding
encoded_cat_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)

# Combine numeric + categorical feature names
all_feature_names = numeric_features + list(encoded_cat_names)

# Create a DataFrame with transformed data
X_transformed_df = pd.DataFrame(X_transformed, columns=all_feature_names)

print("✅ Transformed feature preview:")
print(X_transformed_df.head())
print(f"Shape after transformation: {X_transformed_df.shape}")
print(all_feature_names)







