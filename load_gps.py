"""
load_gps.py
-----------
Minimal working example for loading and inspecting the SMF-trips dataset.
The SMF-trips dataset comprises GPS trajectory data organised as per-session
Parquet files, indexed by a trips metadata table (trips.tsv).

Repository structure assumed:
    SMF-dataset/
    |-- trips.tsv
    |-- gps_trajectories/
    |   |-- 997.parquet
    |   |-- 998.parquet
    |   `-- ...

Requirements: pandas, pyarrow
"""

import os
import pandas as pd

# -------------------------------------------------------------------
# Paths — adjust to your local repository root
# -------------------------------------------------------------------
REPO_ROOT        = "SMF-dataset"
TRIPS_META       = os.path.join(REPO_ROOT, "trips.tsv")
GPS_DIR          = os.path.join(REPO_ROOT, "gps_trajectories")

# -------------------------------------------------------------------
# 1. Load the trips metadata table
# -------------------------------------------------------------------
trips = pd.read_csv(TRIPS_META, sep="\t")
print(f"Trips metadata: {len(trips)} records")
print(trips.head(), "\n")

# -------------------------------------------------------------------
# 2. Load a single GPS trajectory file by session ID
# -------------------------------------------------------------------
session_id = trips["sessionID"].iloc[0]          # take first session as example
gps_file   = os.path.join(GPS_DIR, f"{session_id}.parquet")
gps        = pd.read_parquet(gps_file)

# Convert Unix epoch timestamp to human-readable datetime
gps["datetime"] = pd.to_datetime(gps["seconds"], unit="s", utc=True)

print(f"GPS trajectory for session {session_id}: {len(gps)} records")
print(gps.head(), "\n")

# -------------------------------------------------------------------
# 3. Load all GPS trajectories for a given travel mode
# -------------------------------------------------------------------
mode        = "foot"                              # change as needed
mode_trips  = trips[trips["travel_mode"] == mode]
print(f"Loading {len(mode_trips)} '{mode}' trips...\n")

gps_all = []
for _, row in mode_trips.iterrows():
    f = os.path.join(GPS_DIR, f"{row['sessionID']}.parquet")
    if os.path.exists(f):
        df              = pd.read_parquet(f)
        df["sessionID"] = row["sessionID"]
        df["tripID"]    = row["tripID"]
        gps_all.append(df)

gps_mode = pd.concat(gps_all, ignore_index=True)
print(f"Total GPS records for '{mode}' trips: {len(gps_mode)}")
print(gps_mode.head())