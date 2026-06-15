import pandas as pd
import matplotlib.pyplot as plt
import os

# ----------------------
# Load data
# ----------------------
os.chdir('MLT-dataset')
filepath = 'mtl_mode_summary.csv'

# ----------------------
# Global plotting config
# ----------------------

TITLE_SIZE = 16
AXIS_LABEL_SIZE = 16
TICK_LABEL_SIZE = 13
LEGEND_SIZE = 12


mode_map = {
    "Transport collectif": "Public Transport",
    "À pied": "Foot",
    "Voiture / Moto": "Car/Motorcycle",
    "Vélo": "Bike",
    "Autopartage": "Carsharing",
    "Taxi": "Taxi",
    "Autre": "Other",
    "ND": "NA"
}


# ----------------------
# Plot function
# ----------------------
def load_mode_data(csv_file, remove_na=True):

    df = pd.read_csv(csv_file)

    df["mode"] = df["mode"].map(mode_map)

    if remove_na:
        df = df[df["mode"] != "NA"]

    df = df.sort_values("n_points", ascending=False)

    df["pct_points"] = 100 * df["n_points"] / df["n_points"].sum()
    df["pct_trips"] = 100 * df["n_trips"] / df["n_trips"].sum()

    return df

def plot_mode_distribution(
        csv_file,
        remove_na=True,
        save_prefix="mtl_mode_distribution"
    ):

    # Load data
    df = pd.read_csv(csv_file)

    # Translate labels
    df["mode"] = df["mode"].map(mode_map)

    # Optional cleaning
    if remove_na:
        df = df[df["mode"] != "NA"]

    # Sort for visualization
    df = df.sort_values("n_points", ascending=False)

    # Percentages
    df["pct_points"] = 100 * df["n_points"] / df["n_points"].sum()
    df["pct_trips"] = 100 * df["n_trips"] / df["n_trips"].sum()

    # ----------------------
    # Points distribution
    # ----------------------

    plt.figure(figsize=(10,6))

    plt.bar(df["mode"], df["n_points"])

    plt.title(
        "GPS Points Distribution by Travel Mode",
        fontsize=TITLE_SIZE
    )

    plt.xlabel(
        "Transport Mode",
        fontsize=AXIS_LABEL_SIZE
    )

    plt.ylabel(
        "Number of GPS Points",
        fontsize=AXIS_LABEL_SIZE
    )

    plt.xticks(rotation=45, fontsize=TICK_LABEL_SIZE)
    plt.yticks(fontsize=TICK_LABEL_SIZE)

    for i, v in enumerate(df["n_points"]):

        plt.text(
            i,
            v,
            f"{df['pct_points'].iloc[i]:.1f}%",
            ha='center',
            fontsize=LEGEND_SIZE
        )

    plt.tight_layout()

    plt.savefig(
        f"{save_prefix}_points.png",
        dpi=300,
        bbox_inches="tight"
    )

    # ----------------------
    # Trips distribution
    # ----------------------

    plt.figure(figsize=(10,6))

    plt.bar(df["mode"], df["n_trips"])

    plt.title(
        "Trips Distribution by Travel Mode",
        fontsize=TITLE_SIZE
    )

    plt.xlabel(
        "Transport Mode",
        fontsize=AXIS_LABEL_SIZE
    )

    plt.ylabel(
        "Number of Trips",
        fontsize=AXIS_LABEL_SIZE
    )

    plt.xticks(rotation=45, fontsize=TICK_LABEL_SIZE)
    plt.yticks(fontsize=TICK_LABEL_SIZE)

    for i, v in enumerate(df["n_trips"]):

        plt.text(
            i,
            v,
            f"{df['pct_trips'].iloc[i]:.1f}%",
            ha='center',
            fontsize=LEGEND_SIZE
        )

    plt.tight_layout()

    plt.savefig(
        f"{save_prefix}_trips.png",
        dpi=300,
        bbox_inches="tight"
    )

def plot_mode_1x2(csv_file):

    df = load_mode_data(csv_file)

    fig, axes = plt.subplots(1,2, figsize=(14,6))

    # Points
    axes[0].bar(df["mode"], df["n_points"])

    axes[0].set_title(
        "GPS Points Distribution",
        fontsize=TITLE_SIZE
    )

    axes[0].set_xlabel(
        "Transport Mode",
        fontsize=AXIS_LABEL_SIZE
    )

    axes[0].set_ylabel(
        "Number of GPS Points",
        fontsize=AXIS_LABEL_SIZE
    )

    axes[0].tick_params(axis='x', rotation=45, labelsize=TICK_LABEL_SIZE)
    axes[0].tick_params(axis='y', labelsize=TICK_LABEL_SIZE)


    # Trips
    axes[1].bar(df["mode"], df["n_trips"])

    axes[1].set_title(
        "Trips Distribution",
        fontsize=TITLE_SIZE
    )

    axes[1].set_xlabel(
        "Transport Mode",
        fontsize=AXIS_LABEL_SIZE
    )

    axes[1].set_ylabel(
        "Number of Trips",
        fontsize=AXIS_LABEL_SIZE
    )

    axes[1].tick_params(axis='x', rotation=45, labelsize=TICK_LABEL_SIZE)
    axes[1].tick_params(axis='y', labelsize=TICK_LABEL_SIZE)


    plt.tight_layout()

    plt.savefig(
        "mtl_mode_1x2.png",
        dpi=300,
        bbox_inches="tight"
    )


# ==========================
# FUNCTION 2
# Combined plot with legend
# ==========================

def plot_mode_combined(csv_file):

    df = load_mode_data(csv_file)

    x = range(len(df))

    plt.figure(figsize=(10,6))

    plt.bar(
        x,
        df["n_points"],
        label="GPS Points"
    )

    plt.bar(
        x,
        df["n_trips"],
        label="Trips",
        alpha=0.7
    )

    plt.title(
        "Transport Mode Distribution",
        fontsize=TITLE_SIZE
    )

    plt.xlabel(
        "Transport Mode",
        fontsize=AXIS_LABEL_SIZE
    )

    plt.ylabel(
        "Count",
        fontsize=AXIS_LABEL_SIZE
    )

    plt.xticks(
        x,
        df["mode"],
        rotation=45,
        fontsize=TICK_LABEL_SIZE
    )

    plt.yticks(fontsize=TICK_LABEL_SIZE)

    plt.legend(fontsize=LEGEND_SIZE)

    plt.tight_layout()

    plt.savefig(
        "mtl_mode_combined.png",
        dpi=300,
        bbox_inches="tight"
    )

# ----------------------
# Run
# ----------------------

# plot_mode_distribution(filepath)
# plot_mode_1x2(filepath)
plot_mod

e_combined(filepath)