import pandas as pd

from app.simulator import BASELINE , DEFAULT_LINKS

TECHNOLOGY = {link["id"]: link["technology"] for link in DEFAULT_LINKS}

FEATURES = [
    "latency_ratio",
    "jitter_ratio",
    "packet_loss_pct",
    "snr_drop",
    "utilization_pct",
    "rain_mm_h",
    "is_down",
]


def build_features(df):
    """Compare every reading with the normal value for its link's technology."""
    tech = df["link_id"].map(TECHNOLOGY)
    normal_latency = tech.map(lambda t: BASELINE[t]["latency"])
    normal_jitter = tech.map(lambda t: BASELINE[t]["jitter"])
    normal_snr = tech.map(lambda t: BASELINE[t]["snr"])

    out = pd.DataFrame(index=df.index)
    out["is_down"] = df["latency_ms"].isna().astype(int)
    # A dead link has no latency or SNR, so we use the worst sensible values.
    out["latency_ratio"] = (df["latency_ms"] / normal_latency).fillna(5.0)
    out["jitter_ratio"] = (df["jitter_ms"] / normal_jitter).fillna(5.0)
    out["snr_drop"] = (normal_snr - df["snr_db"]).fillna(20.0)
    out["packet_loss_pct"] = df["packet_loss_pct"]
    out["utilization_pct"] = df["utilization_pct"]
    out["rain_mm_h"] = df["rain_mm_h"]
    return out[FEATURES]