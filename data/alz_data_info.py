import pandas as pd
import json
from pathlib import Path

# Load your dataset
df = pd.read_csv("alz_data_seven_races.csv")

# Compute medians
medians = {
    "moca_score": float(df["MOCA"].median()),
    "adas13_score": float(df["ADAS13"].median()),
    "cdr_sum": float(df["CDSUM"].median()),
    "education_years": float(df["PTEDUCAT"].median()),
    "faq_total": float(df["FAQTOTAL"].median()),
}

print("📊 Median values:")
for k, v in medians.items():
    print(f"{k}: {v}")

# Save to JSON
output_path = Path("backend/app/clinical/alzheimer/model/medians.json")
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w") as f:
    json.dump(medians, f, indent=4)

print(f"✅ Medians saved to {output_path}")
