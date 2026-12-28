"""Train a Random Forest that names the fault, and explain it with SHAP.

Run from the backend folder:  python -m scripts.train_classifier
"""

from pathlib import Path

import joblib
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from ml.features import FEATURES, build_features

DATA = Path("data/telemetry.csv")
MODEL = Path("models/fault_classifier.joblib")
TRAIN_DAYS = 10


def explain_one(explainer, model, row, title):
    """Print the top reasons behind one prediction."""
    features = build_features(row)
    predicted = model.predict(features)[0]
    confidence = model.predict_proba(features)[0].max()
    class_index = list(model.classes_).index(predicted)

    values = explainer.shap_values(features)[0, :, class_index]
    reasons = sorted(zip(FEATURES, features.iloc[0], values), key=lambda r: -abs(r[2]))

    print(f"\n{title}")
    print(f"  True answer: {row['label'].iloc[0]}")
    print(f"  Predicted:   {predicted} ({confidence:.0%} sure)")
    print("  Top reasons:")
    for name, value, impact in reasons[:3]:
        direction = "towards" if impact > 0 else "away from"
        print(f"    {name:<16}= {value:>7.2f}  pushed {direction} {predicted} ({impact:+.2f})")


def main():
    df = pd.read_csv(DATA, parse_dates=["ts"])

    start = df["ts"].min()
    cutoff = start + pd.to_timedelta(TRAIN_DAYS, unit="D")
    train = df[df["ts"] < cutoff]
    test = df[df["ts"] >= cutoff]

    # This time the model DOES learn from the labels.
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(build_features(train), train["label"])

    predicted = model.predict(build_features(test))
    print(classification_report(test["label"], predicted, digits=3))

    labels = list(model.classes_)
    matrix = confusion_matrix(test["label"], predicted, labels=labels)
    print("Confusion matrix (rows = true answer, columns = prediction):")
    print(pd.DataFrame(matrix, index=labels, columns=[l[:8] for l in labels]).to_string())

    importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("\nWhich features matter most overall:")
    for name, value in importance.items():
        print(f"  {name:<16}{value:.1%}")

    explainer = shap.TreeExplainer(model)
    for label in ["rain_fade", "antenna_misalignment"]:
        rows = test[test["label"] == label]
        explain_one(explainer, model, rows.iloc[[len(rows) // 2]], f"Example: one {label} reading")

    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL)
    print(f"\nModel saved to {MODEL}")


if __name__ == "__main__":
    main()