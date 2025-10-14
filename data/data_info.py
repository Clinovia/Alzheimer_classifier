import pandas as pd
import numpy as np
import json
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# -----------------------------
# 1. Load raw dataset
# -----------------------------
df = pd.read_csv("data_M1_with_age.csv")

# Drop unnecessary columns
columns_to_drop = ["RID", "PTDOB", "PTDOBYY", "VISDATE", "PTETHCAT"]  # keep race
df.drop(columns=columns_to_drop, inplace=True, errors="ignore")

print(df.head())
print(df.info())
print(df.describe())

# -----------------------------
# 2. Filter only single races (no '|') and keep PTRACCAT in 1-7
# -----------------------------
df_single_race = df[~df['PTRACCAT'].astype(str).str.contains(r'\|')]
df_single_race = df_single_race[df_single_race['PTRACCAT'].isin(range(1, 8))]

# Keep only single-race entries (no '|')
df_single_race = df[~df['PTRACCAT'].astype(str).str.contains(r'\|')].copy()

# Convert PTRACCAT to int
df_single_race['PTRACCAT'] = df_single_race['PTRACCAT'].astype(int)

# Keep only PTRACCAT 1-7
df_single_race = df_single_race[df_single_race['PTRACCAT'].between(1,7)]

# Save to CSV
df_single_race.to_csv("alz_data.csv", index=False)

# Check
print(df_single_race['PTRACCAT'].value_counts())

