"""Check live readings with the trained models and explain what they find."""

from pathlib import Path

import joblib
import pandas as pd
import shap

from .features import FEATURES, build_features

ANOMALY_MODEL = Path("models/anomaly_iforest.joblib")
CLASSIFIER_MODEL = Path("models/fault_classifier.joblib")


class FaultDetector:
    def __init__(self):
        self.anomaly_model = joblib.load(ANOMALY_MODEL)
        self.classifier = joblib.load(CLASSIFIER_MODEL)
        self.explainer = shap.TreeExplainer(self.classifier)

    def check(self, readings):
        """Return one result per reading: what we think is happening, and why."""
        df = pd.DataFrame(readings)
        features = build_features(df)

        unusual = self.anomaly_model.predict(features) == -1
        labels = self.classifier.predict(features)
        confidence = self.classifier.predict_proba(features).max(axis=1)

        results = []
        for i, reading in enumerate(readings):
            if labels[i] != "normal":
                diagnosis = str(labels[i])
            elif unusual[i]:
                diagnosis = "unknown_anomaly"
            else:
                diagnosis = "normal"

            result = {
                "link_id": reading["link_id"],
                "diagnosis": diagnosis,
                "confidence": round(float(confidence[i]), 3),
                "reasons": [],
            }
            if diagnosis not in ("normal", "unknown_anomaly"):
                result["reasons"] = self._reasons(features.iloc[[i]], diagnosis)
            results.append(result)
        return results

    def _reasons(self, row, diagnosis):
        """The three features that pushed hardest towards this diagnosis."""
        class_index = list(self.classifier.classes_).index(diagnosis)
        values = self.explainer.shap_values(row)[0, :, class_index]
        ranked = sorted(zip(FEATURES, row.iloc[0], values), key=lambda r: -abs(r[2]))
        return [
            {"feature": name, "value": round(float(value), 2), "impact": round(float(impact), 3)}
            for name, value, impact in ranked[:3]
        ]