import os
import csv
from datetime import datetime

DATA_DIR = "data/geolife-combined-sina-dabiri"
OUTPUT_FILE = "trip_summary.csv"

LABEL_TIME_FMT = "%Y/%m/%d %H:%M:%S"

def parse_label_file(label_path):
    trips = []
    with open(label_path, "r") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            start, end, mode = parts
            start_dt = datetime.strptime(start, LABEL_TIME_FMT)
            end_dt = datetime.strptime(end, LABEL_TIME_FMT)
            trips.append((start_dt, end_dt, mode))
    return trips


def parse_plt_file(plt_path):
    """Return list of datetime objects for valid GPS points."""
    points = []
    with open(plt_path, "r") as f:
        for _ in range(6):
            next(f)  # skip geolife header

        for line in f:
            parts = line.strip().split(",")

            # Must be exactly 7 fields for a valid GPS trace
            if len(parts) != 7:
                # Debug skipped line
                # print(f"Skipping invalid PLT row: {line.strip()}")
                continue

            date_str = parts[5].strip()
            time_str = parts[6].strip()

            try:
                dt = datetime.strptime(date_str + " " + time_str, "%Y-%m-%d %H:%M:%S")
                points.append(dt)
            except Exception:
                # Debug invalid timestamp rows
                # print(f"Invalid timestamp row skipped: {line.strip()}")
                continue

    return points


def count_points_in_trip(points, start_time, end_time):
    return sum(1 for p in points if start_time <= p <= end_time)


def process_user(user_id):
    print(f"\n=== Processing USER {user_id} ===")

    label_file = os.path.join(DATA_DIR, f"labels{user_id}.txt")
    plt_file = os.path.join(DATA_DIR, f"combined{user_id}.plt")

    if not (os.path.exists(label_file) and os.path.exists(plt_file)):
        print(f"User {user_id}: missing files → skipped.")
        return []

    trips = parse_label_file(label_file)
    print(f"  Loaded {len(trips)} labeled trips")

    gps_points = parse_plt_file(plt_file)
    print(f"  Loaded {len(gps_points)} GPS points")

    output_rows = []
    for ti, (start, end, mode) in enumerate(trips, start=1):
        print(f"    Trip {ti} → {mode}")
        count = count_points_in_trip(gps_points, start, end)
        print(f"       GPS points matched: {count}")

        output_rows.append([user_id, ti, mode, count])

    return output_rows


def main():
    user_ids = []

    for fname in os.listdir(DATA_DIR):
        if fname.startswith("labels") and fname.endswith(".txt"):
            uid = fname.replace("labels", "").replace(".txt", "")
            user_ids.append(uid)

    user_ids = sorted(user_ids, key=lambda x: int(x))

    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "trip_id", "mode", "num_gps_points"])

    with open(OUTPUT_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        for uid in user_ids:
            rows = process_user(uid)
            for r in rows:
                writer.writerow(r)

    print("\n✓ Processing complete.")
    print(f"Output saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
