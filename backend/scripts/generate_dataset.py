"""Create a labelled dataset for training the AI models.

Run from the backend folder:  python -m scripts.generate_dataset
"""

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from app.simulator import DEFAULT_LINKS, FAULT_TYPES, NetworkSimulator

DAYS = 14
TICKS_PER_DAY = 1440  # one tick = one minute
FAULTS_PER_LINK_PER_DAY = 2
SEED = 42
OUTPUT = Path("data/telemetry.csv")


def faults_for(technology):
    """The fault types that can happen on this kind of link."""
    return [name for name, allowed in FAULT_TYPES.items() if technology in allowed]


def main():
    simulator = NetworkSimulator(DEFAULT_LINKS, seed=SEED, ticks_per_day=TICKS_PER_DAY)
    rng = np.random.default_rng(SEED + 1)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    chance = FAULTS_PER_LINK_PER_DAY / TICKS_PER_DAY

    OUTPUT.parent.mkdir(exist_ok=True)
    counts = {}

    with OUTPUT.open("w", newline="") as file:
        writer = None

        for tick in range(DAYS * TICKS_PER_DAY):
            # Sometimes start a random fault on a healthy link.
            for link in DEFAULT_LINKS:
                if link["id"] not in simulator.faults and rng.random() < chance:
                    fault_type = rng.choice(faults_for(link["technology"]))
                    duration = int(rng.integers(15, 90))
                    simulator.inject(link["id"], str(fault_type), duration)

            # Remember the true answer before the tick moves on.
            labels = {link_id: fault["type"] for link_id, fault in simulator.faults.items()}
            timestamp = (start + timedelta(minutes=tick)).isoformat()

            for reading in simulator.step():
                label = labels.get(reading["link_id"], "normal")
                row = {"ts": timestamp, **reading, "label": label}

                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                counts[label] = counts.get(label, 0) + 1

    total = sum(counts.values())
    print(f"Saved {total:,} rows to {OUTPUT}")
    for label, count in sorted(counts.items(), key=lambda item: -item[1]):
        print(f"  {label:<22}{count:>8,}  ({count / total:.1%})")


if __name__ == "__main__":
    main()