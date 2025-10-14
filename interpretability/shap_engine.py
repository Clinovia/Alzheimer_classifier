# interpretability/shap_engine.py
import shap
import matplotlib.pyplot as plt
import pandas as pd
from io import BytesIO
import base64


class SHAPExplainer:
    def __init__(self, model, X_train):
        """
        Initialize SHAP TreeExplainer.

        Args:
            model: Trained tree-based model (e.g., XGBoost, RandomForest).
            X_train: Preprocessed training data (used to initialize explainer).
        """
        self.explainer = shap.TreeExplainer(model, X_train)
        self.classes = ['CN', 'MCI', 'AD']

    def global_plot(self, X_sample):
        """
        Generate global feature importance plot (mean |SHAP|) as base64 image.

        Args:
            X_sample (pd.DataFrame): Sample of preprocessed data.

        Returns:
            str: Base64-encoded PNG image.
        """
        shap_values = self.explainer.shap_values(X_sample)

        plt.figure(figsize=(10, 6))

        if isinstance(shap_values, list):
            mean_shap = sum(abs(sv).mean(axis=0) for sv in shap_values) / len(shap_values)
        else:
            mean_shap = abs(shap_values).mean(axis=0)

        feature_importance = pd.DataFrame({
            'feature': X_sample.columns,
            'importance': mean_shap
        }).sort_values('importance', ascending=True)

        plt.barh(feature_importance['feature'], feature_importance['importance'], color='steelblue')
        plt.xlabel("Mean |SHAP Value|")
        plt.title("Global Feature Importance")
        plt.tight_layout()

        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close()
        buf.seek(0)
        return base64.b64encode(buf.getvalue()).decode('utf-8')

    def patient_force_plot(self, X_row, class_index=0):
        """
        Generate SHAP force plot for a single patient (for a given class).

        Args:
            X_row (pd.DataFrame): Single preprocessed patient row.
            class_index (int): 0=CN, 1=MCI, 2=AD.

        Returns:
            str: HTML string of force plot (can be embedded).
        """
        shap_values = self.explainer.shap_values(X_row)[class_index]
        expected_value = self.explainer.expected_value[class_index]

        force_plot = shap.force_plot(expected_value, shap_values, X_row.iloc[0], show=False)
        return shap.save_html("", force_plot)