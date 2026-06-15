"""
join_example.py
---------------
Minimal working example demonstrating how to combine the SMF-trips and
SMF-wifi datasets via the shared session_id key. This enables joint analysis
of GPS mobility traces and Wi-Fi coverage observations collected during the
same trip, for example to study Wi-Fi availability as a function of
transportation mode or geographic location.

Repository structure assumed:
    SMF-dataset/
    |-- trips.tsv
    |-- wifi_data.tsv
    |-- gps_trajectories/
    |   `-- ...
    |-- wifi_data/
    |   `-- ...

Requirements: pandas, pyarrow
"""

import os
import pandas as pd

# -------------------------------------------------------------------
# Paths — adjust to your local repository root
# -------------------------------------------------------------------
REPO_ROOT  = "SMF-dataset"
TRIPS_META = os.path.join(REPO_ROOT, "trips.tsv")
WIFI_META  = os.path.join(REPO_ROOT, "wifi_data.tsv")
GPS_DIR    = os.path.join(REPO_ROOT, "gps_trajectories")
WIFI_DIR   = os.path.join(REPO_ROOT, "wifi_data")

# -------------------------------------------------------------------
# 1. Load metadata tables and find sessions common to both datasets
# -------------------------------------------------------------------
trips     = pd.read_csv(TRIPS_META, sep="\t")
wifi_meta = pd.read_csv(WIFI_META,  sep="\t")

common_sessions = set(trips["sessionID"]).intersection(
                  set(wifi_meta["session_id"]))
print(f"Sessions present in both datasets: {len(common_sessions)}\n")

# -------------------------------------------------------------------
# 2. Load GPS and Wi-Fi data for a single shared session
# -------------------------------------------------------------------
session_id = next(iter(common_sessions))          # take first shared session

gps  = pd.read_parquet(os.path.join(GPS_DIR,  f"{session_id}.parquet"))
wifi = pd.read_parquet(os.path.join(WIFI_DIR, f"{session_id}.parquet"))

# Convert Unix epoch timestamps to human-readable datetime
gps["datetime"]  = pd.to_datetime(gps["seconds"],  unit="s", utc=True)
wifi["datetime"] = pd.to_datetime(wifi["seconds"], unit="s", utc=True)

print(f"Session {session_id}:")
print(f"  GPS records  : {len(gps)}")
print(f"  Wi-Fi records: {len(wifi)}\n")

# -------------------------------------------------------------------
# 3. Temporally align GPS and Wi-Fi observations via merge_asof
#    Each Wi-Fi scan is matched to the nearest preceding GPS fix,
#    propagating the geographic coordinates to the Wi-Fi record.
# -------------------------------------------------------------------
gps  = gps.sort_values("seconds")
wifi = wifi.sort_values("seconds")

wifi_georef = pd.merge_asof(
    wifi,
    gps[["seconds", "lat", "lon", "speed", "track"]],
    on="seconds",
    direction="nearest"
)

print("Georeferenced Wi-Fi scans (first 5 records):")
print(wifi_georef.head(), "\n")

# -------------------------------------------------------------------
# 4. Extend to multiple sessions, grouped by travel mode
# -------------------------------------------------------------------
mode         = "car"                              # change as needed
mode_session = trips[trips["travel_mode"] == mode]["sessionID"].unique()
shared_mode  = [s for s in mode_session if s in common_sessions]
print(f"Loading {len(shared_mode)} '{mode}' sessions with both GPS "
      f"and Wi-Fi data...\n")

combined = []
for sid in shared_mode:
    gps_f  = os.path.join(GPS_DIR,  f"{sid}.parquet")
    wifi_f = os.path.join(WIFI_DIR, f"{sid}.parquet")
    if not (os.path.exists(gps_f) and os.path.exists(wifi_f)):
        continue

    g = pd.read_parquet(gps_f).sort_values("seconds")
    w = pd.read_parquet(wifi_f).sort_values("seconds")

    w = pd.merge_asof(
        w,
        g[["seconds", "lat", "lon", "speed", "track"]],
        on="seconds",
        direction="nearest"
    )
    w["sessionID"]    = sid
    w["travel_mode"]  = mode
    combined.append(w)

combined = pd.concat(combined, ignore_index=True)
print(f"Total georeferenced Wi-Fi records for '{mode}' trips: "
      f"{len(combined)}")
print(combined.head())