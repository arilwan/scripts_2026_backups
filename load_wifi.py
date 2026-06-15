"""
load_wifi.py
------------
Minimal working example for loading and inspecting the SMF-wifi dataset.
The SMF-wifi dataset comprises Wi-Fi scan observations organised as per-session
Parquet files, indexed by a Wi-Fi metadata table (wifi_data.tsv).

Repository structure assumed:
    SMF-dataset/
    |-- wifi_data.tsv
    |-- wifi_data/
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
WIFI_META        = os.path.join(REPO_ROOT, "wifi_data.tsv")
WIFI_DIR         = os.path.join(REPO_ROOT, "wifi_data")

# -------------------------------------------------------------------
# 1. Load the Wi-Fi metadata table
# -------------------------------------------------------------------
wifi_meta = pd.read_csv(WIFI_META, sep="\t")
print(f"Wi-Fi metadata: {len(wifi_meta)} records")
print(wifi_meta.head(), "\n")

# -------------------------------------------------------------------
# 2. Load a single Wi-Fi scan file by session ID
# -------------------------------------------------------------------
session_id = wifi_meta["session_id"].iloc[0]     # take first session as example
wifi_file  = os.path.join(WIFI_DIR, f"{session_id}.parquet")
wifi       = pd.read_parquet(wifi_file)

# Convert Unix epoch timestamp to human-readable datetime
wifi["datetime"] = pd.to_datetime(wifi["seconds"], unit="s", utc=True)

print(f"Wi-Fi scans for session {session_id}: {len(wifi)} records")
print(wifi.head(), "\n")

# -------------------------------------------------------------------
# 3. Load all Wi-Fi scans for a given access point (MAC address)
# -------------------------------------------------------------------
target_mac   = wifi_meta["mac_addr"].iloc[0]     # take first AP as example
ap_sessions  = wifi_meta[wifi_meta["mac_addr"] == target_mac]["session_id"].unique()
print(f"Loading {len(ap_sessions)} sessions containing AP {target_mac}...\n")

wifi_all = []
for sid in ap_sessions:
    f = os.path.join(WIFI_DIR, f"{sid}.parquet")
    if os.path.exists(f):
        df               = pd.read_parquet(f)
        df["session_id"] = sid
        # retain only observations for the target AP
        df               = df[df["mac_addr"] == target_mac]
        wifi_all.append(df)

wifi_ap = pd.concat(wifi_all, ignore_index=True)
print(f"Total Wi-Fi records for AP {target_mac}: {len(wifi_ap)}")
print(wifi_ap.head())