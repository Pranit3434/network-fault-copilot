import math

import numpy as np

# Every fault we can create, and the technologies it can happen on.
FAULT_TYPES = {
    "rain_fade": ["satellite"],
    "antenna_misalignment": ["satellite"],
    "congestion": ["satellite", "4g"],
    "link_down": ["satellite", "4g"],
}

# Normal operating values for each technology.
BASELINE = {
    "satellite": {"latency": 600.0, "jitter": 12.0, "loss": 0.2, "snr": 12.0},
    "4g": {"latency": 45.0, "jitter": 6.0, "loss": 0.1, "snr": 18.0},
}

DEFAULT_LINKS = [
    {"id": 1, "name": "MUM-SAT-01", "city": "Mumbai", "technology": "satellite"},
    {"id": 2, "name": "PUN-SAT-01", "city": "Pune", "technology": "satellite"},
    {"id": 3, "name": "NAG-SAT-01", "city": "Nagpur", "technology": "satellite"},
    {"id": 4, "name": "MUM-4G-01", "city": "Mumbai", "technology": "4g"},
    {"id": 5, "name": "PUN-4G-01", "city": "Pune", "technology": "4g"},
    {"id": 6, "name": "NSK-4G-01", "city": "Nashik", "technology": "4g"},
]


class NetworkSimulator:
    def __init__(self, links, seed=None, ticks_per_day=1440):
        self.links = {link["id"]: link for link in links}
        self.rng = np.random.default_rng(seed)
        self.ticks_per_day = ticks_per_day
        self.tick = 0
        self.faults = {}

    def inject(self, link_id, fault_type, duration):
        """Start a fault on one link. Duration is in ticks."""
        if link_id not in self.links:
            raise ValueError("Link not found")
        if fault_type not in FAULT_TYPES:
            raise ValueError("Unknown fault type")
        if self.links[link_id]["technology"] not in FAULT_TYPES[fault_type]:
            raise ValueError(f"{fault_type} cannot happen on this link")
        if link_id in self.faults:
            raise ValueError("This link already has a fault")
        if duration < 1:
            raise ValueError("Duration must be at least 1 tick")

        self.faults[link_id] = {"type": fault_type, "duration": duration, "elapsed": 0}

    def step(self):
        """Move forward one tick and return one reading per link."""
        readings = [self._read(link) for link in self.links.values()]
        self._age_faults()
        self.tick += 1
        return readings

    def _age_faults(self):
        """Move every fault forward one tick and remove the finished ones."""
        for link_id, fault in list(self.faults.items()):
            fault["elapsed"] += 1
            if fault["elapsed"] >= fault["duration"]:
                del self.faults[link_id]

    def _strength(self, fault):
        """How strong the fault is right now, from 0 (none) to 1 (full)."""
        if fault["type"] in ("rain_fade", "congestion"):
            progress = (fault["elapsed"] + 1) / (fault["duration"] + 1)
            return math.sin(math.pi * progress)
        return 1.0

    def _read(self, link):
        rng = self.rng
        base = BASELINE[link["technology"]]

        # Traffic follows a daily cycle: quiet at night, busy in the day.
        day = 2 * math.pi * self.tick / self.ticks_per_day
        utilization = 45 - 20 * math.cos(day) + rng.normal(0, 4)

        latency = base["latency"] * (1 + rng.normal(0, 0.02))
        jitter = base["jitter"] * (1 + rng.normal(0, 0.12))
        loss = rng.exponential(base["loss"])
        snr = base["snr"] + rng.normal(0, 0.35)
        rain = max(0.0, rng.normal(0, 1.0))

        fault = self.faults.get(link["id"])
        if fault:
            strength = self._strength(fault)

            if fault["type"] == "rain_fade":
                rain += 45 * strength
                snr -= 8 * strength
                loss += 18 * strength**2
                jitter += 25 * strength
                latency += 60 * strength

            elif fault["type"] == "antenna_misalignment":
                snr -= 6
                loss += 9 + rng.normal(0, 1)
                jitter += 15

            elif fault["type"] == "congestion":
                slowdown = 0.5 if link["technology"] == "satellite" else 3
                utilization += (98 - utilization) * strength
                latency *= 1 + slowdown * strength
                jitter += 35 * strength
                loss += 6 * strength**2

            elif fault["type"] == "link_down":
                return {
                    "link_id": link["id"],
                    "latency_ms": None,
                    "jitter_ms": None,
                    "packet_loss_pct": 100.0,
                    "snr_db": None,
                    "utilization_pct": 0.0,
                    "rain_mm_h": round(float(rain), 2),
                }

        return {
            "link_id": link["id"],
            "latency_ms": round(float(latency), 2),
            "jitter_ms": round(float(jitter), 2),
            "packet_loss_pct": round(float(min(loss, 100)), 2),
            "snr_db": round(float(snr), 2),
            "utilization_pct": round(float(min(max(utilization, 0), 100)), 2),
            "rain_mm_h": round(float(rain), 2),
        }


if __name__ == "__main__":
    simulator = NetworkSimulator(DEFAULT_LINKS, seed=42)
    simulator.inject(1, "rain_fade", 9)
    simulator.inject(2, "antenna_misalignment", 9)
    simulator.inject(3, "link_down", 9)
    simulator.inject(4, "congestion", 9)

    for tick in range(1, 11):
        readings = simulator.step()
        if tick in (1, 5, 10):
            print(f"\nTick {tick}")
            for reading in readings[:4]:
                print(reading)