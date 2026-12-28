"""Train an Isolation Forest to spot unusual readings, then test it.

Run from the backend folder:  python -m scripts.train_anomaly
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

from ml.features import FEATURES, build_features

DATA = Path("data/telemetry.csv")
MODEL = Path("models/anomaly_iforest.joblib")
TRAIN_DAYS = 10


def main():
    df = pd.read_csv(DATA, parse_dates=["ts"])
    df["is_fault"] = (df["label"] != "normal").astype(int)

    # Split by time: learn from the first 10 days, test on the last 4.
    start = df["ts"].min()
    cutoff = start + pd.to_timedelta(TRAIN_DAYS, unit="D")
    train = df[df["ts"] < cutoff]
    test = df[df["ts"] >= cutoff]
    print(f"Train: {len(train):,} rows (days 1-{TRAIN_DAYS})")
    print(f"Test:  {len(test):,} rows (days {TRAIN_DAYS + 1}-14)\n")

    # The model never sees a label. It only learns what is common.
    model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    model.fit(build_features(train))

    # predict gives -1 for "unusual" and 1 for "normal".
    test = test.copy()
    test["flagged"] = (model.predict(build_features(test)) == -1).astype(int)

    truth, guess = test["is_fault"], test["flagged"]
    print(f"Precision: {precision_score(truth, guess):.1%}  (of the alarms, how many were real faults)")
    print(f"Recall:    {recall_score(truth, guess):.1%}  (of the real faults, how many we caught)")
    print(f"F1 score:  {f1_score(truth, guess):.1%}  (one number that balances both)\n")

    false_alarms = int(((guess == 1) & (truth == 0)).sum())
    test_days = (test["ts"].max() - test["ts"].min()).total_seconds() / 86400
    print(f"False alarms: {false_alarms:,} in {test_days:.0f} days "
          f"(about {false_alarms / test_days / 6:.0f} per link per day)\n")

    print("Caught, by fault type:")
    for label, group in test[test["is_fault"] == 1].groupby("label"):
        print(f"  {label:<22}{group['flagged'].mean():>6.1%}  of {len(group):,} rows")

    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL)
    print(f"\nModel saved to {MODEL}")


if __name__ == "__main__":
    main()