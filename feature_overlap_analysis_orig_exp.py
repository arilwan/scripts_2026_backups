import os
from itertools import combinations
import pandas as pd

# ── FEATURE LISTS FROM ORIGINAL EXPERIMENTS (rho = 0.60) ──────────────────────
# Extracted directly from per-class SHAP plots in:
# {dataset}/class-subspace/{clf}/voting-p60/selected_features_plot.png

feature_sets = {
    'SMF2016_RF': {
        'foot': [
            'speed_max', 'speed_p85', 'speed_mean', 'speed_std',
            'speed_p75', 'speed_iqr', 'speed_median', 'speed_mad'
        ],
        'bike': [
            'speed_p85', 'speed_p75', 'speed_p25', 'speed_max',
            'speed_std', 'speed_mean', 'speed_median', 'speed_min',
            'speed_iqr', 'b-rate_p75', 'speed_mad', 'b-rate_p85',
            'b-rate_p25', 'accel_std', 'accel_p25', 'b-rate_iqr'
        ],
        'bus': [
            'b-rate_p85', 'jerk_std', 'speed_max', 'speed_p85',
            'b-rate_fft_top_9', 'jerk_p85', 'speed_mean',
            'b-rate_p75', 'b-rate_iqr', 'jerk_p75', 'jerk_iqr',
            'speed_p75', 'speed_median', 'speed_p25', 'jerk_mad',
            'accel_mad', 'speed_std', 'speed_mad', 'accel_p85',
            'jerk_min', 'jerk_p25'
        ],
        'car': [
            'speed_max', 'speed_std', 'speed_p85', 'speed_mean',
            'speed_p75', 'speed_iqr', 'speed_mad', 'speed_median',
            'speed_p25', 'accel_p85', 'jerk_std', 'speed_min',
            'accel_std', 'b-rate_fft_top_9', 'b-rate_p85'
        ],
        'metro': [
            'b-rate_p85', 'accel_mad', 'speed_std', 'speed_min',
            'accel_fft_top_10', 'speed_p25', 'speed_max',
            'speed_median', 'b-rate_p75', 'jerk_p85', 'speed_p85',
            'speed_p75', 'jerk_iqr', 'jerk_p75', 'speed_mean',
            'jerk_mad', 'jerk_p25', 'accel_p85', 'b-rate_mean',
            'b-rate_mad', 'b-rate_iqr', 'b-rate_std', 'speed_iqr',
            'speed_mad', 'b-rate_median'
        ],
    },

    'SMF2016_XGB': {
        'foot': [
            'speed_mean', 'speed_p85', 'speed_std', 'speed_max',
            'speed_p75', 'b-rate_max', 'speed_p25', 'speed_min',
            'accel_mean', 'accel_min', 'jerk_p25', 'jerk_max',
            'b-rate_p85', 'speed_median', 'accel_std', 'speed_mad',
            'accel_p25', 'b-rate_mean', 'b-rate_fft_top_6',
            'accel_fft_top_5'
        ],
        'bike': [
            'speed_p25', 'b-rate_p25', 'speed_p75', 'speed_median',
            'speed_std', 'accel_p25', 'speed_max', 'accel_iqr',
            'jerk_max', 'jerk_median', 'accel_min', 'accel_median',
            'b-rate_fft_top_2', 'b-rate_fft_top_9', 'accel_p85',
            'accel_fft_top_6', 'b-rate_max', 'speed_mad',
            'b-rate_p85', 'jerk_fft_top_8', 'b-rate_fft_top_6',
            'b-rate_std', 'accel_fft_top_10'
        ],
        'bus': [
            'b-rate_p85', 'jerk_std', 'jerk_p85', 'b-rate_fft_top_9',
            'speed_min', 'accel_mad', 'speed_max', 'speed_p25',
            'speed_p85', 'b-rate_std', 'b-rate_fft_top_6',
            'speed_mad', 'b-rate_p75', 'jerk_iqr', 'speed_mean',
            'accel_p25', 'b-rate_fft_top_7', 'b-rate_mean',
            'accel_median', 'jerk_median', 'accel_fft_top_8',
            'jerk_fft_top_7', 'jerk_fft_top_1', 'speed_median',
            'jerk_min', 'b-rate_max', 'speed_iqr', 'b-rate_median',
            'accel_p85', 'jerk_p25'
        ],
        'car': [
            'speed_max', 'speed_std', 'speed_p85', 'b-rate_std',
            'accel_mad', 'jerk_max', 'accel_mean', 'jerk_p25',
            'speed_mean', 'jerk_p75', 'jerk_std', 'jerk_mean',
            'speed_mad', 'accel_fft_top_5', 'speed_iqr',
            'speed_p25', 'jerk_median', 'b-rate_median',
            'jerk_p85', 'accel_fft_top_4', 'accel_fft_top_9',
            'b-rate_fft_top_4', 'accel_max', 'accel_fft_top_8',
            'accel_fft_top_3', 'b-rate_mean'
        ],
        'metro': [
            'speed_min', 'speed_max', 'speed_p25', 'speed_median',
            'accel_fft_top_10', 'jerk_max', 'accel_fft_top_9',
            'jerk_iqr', 'b-rate_p75', 'jerk_p75', 'speed_std',
            'jerk_fft_top_2', 'b-rate_p85', 'speed_p75',
            'speed_p85', 'jerk_mean', 'jerk_median', 'b-rate_p25',
            'accel_fft_top_5', 'accel_p85', 'b-rate_std',
            'accel_max', 'accel_fft_top_7', 'accel_fft_top_8',
            'b-rate_mad', 'accel_p25', 'b-rate_fft_top_2',
            'accel_fft_top_3'
        ],
    },

    'Geolife_RF': {
        'foot': [
            'speed_p85', 'speed_median', 'speed_p75', 'speed_std',
            'speed_mean', 'speed_max', 'speed_p25', 'speed_iqr'
        ],
        'bike': [
            'speed_median', 'speed_p85', 'speed_max', 'speed_p75',
            'speed_std', 'speed_mean', 'speed_p25', 'speed_iqr',
            'speed_mad', 'speed_min'
        ],
        'bus': [
            'speed_std', 'speed_max', 'speed_p85', 'speed_iqr',
            'accel_std', 'speed_p75', 'speed_mad', 'speed_median',
            'speed_min', 'speed_mean', 'speed_p25', 'accel_mad',
            'jerk_std', 'accel_p85', 'accel_p75', 'jerk_max'
        ],
        'car': [
            'speed_p85', 'speed_std', 'speed_max', 'speed_p75',
            'speed_iqr', 'speed_mad', 'accel_p75', 'speed_mean',
            'accel_mad', 'accel_std', 'accel_p85', 'speed_min',
            'accel_iqr', 'speed_median', 'speed_p25', 'jerk_max',
            'b-rate_mean'
        ],
        'metro': [
            'speed_p85', 'speed_p75', 'speed_mean', 'speed_max',
            'speed_p25', 'speed_median', 'speed_min',
            'jerk_median', 'jerk_p25', 'accel_std', 'jerk_mean',
            'accel_mad', 'jerk_mad'
        ],
    },

    'Geolife_XGB': {
        'foot': [
            'speed_max', 'speed_mean', 'speed_std', 'speed_p85',
            'speed_median', 'speed_min', 'speed_p25',
            'jerk_median', 'accel_max', 'jerk_p85', 'accel_min',
            'b-rate_mean', 'accel_mean', 'jerk_min', 'b-rate_max',
            'accel_median', 'speed_p75', 'accel_std'
        ],
        'bike': [
            'speed_median', 'speed_p85', 'speed_max', 'speed_p75',
            'jerk_p75', 'speed_p25', 'speed_std', 'jerk_mean',
            'speed_mean', 'accel_max', 'jerk_min', 'jerk_std',
            'accel_p25', 'accel_std', 'b-rate_p25', 'accel_min',
            'speed_min', 'jerk_max', 'accel_p75', 'b-rate_mean',
            'b-rate_min', 'jerk_fft_top_10'
        ],
        'bus': [
            'speed_std', 'accel_mean', 'speed_max', 'accel_std',
            'jerk_std', 'jerk_max', 'speed_p85', 'speed_min',
            'accel_max', 'accel_fft_top_10', 'jerk_p85',
            'jerk_p25', 'jerk_mean', 'accel_mad', 'b-rate_mean',
            'b-rate_min', 'b-rate_p25', 'speed_mean', 'accel_p75',
            'accel_median', 'accel_fft_top_9', 'accel_min',
            'accel_fft_top_3', 'jerk_min', 'accel_p25'
        ],
        'car': [
            'speed_max', 'jerk_max', 'speed_std', 'jerk_min',
            'speed_min', 'b-rate_p25', 'jerk_p25', 'b-rate_mean',
            'accel_p85', 'accel_mean', 'accel_p25', 'accel_std',
            'speed_median', 'speed_p25', 'b-rate_median',
            'jerk_fft_top_5', 'jerk_fft_top_9', 'accel_min',
            'jerk_fft_top_7', 'b-rate_min', 'jerk_fft_top_8',
            'jerk_fft_top_10', 'jerk_fft_top_6', 'b-rate_max',
            'accel_min', 'jerk_mad'
        ],
        'metro': [
            'speed_max', 'speed_mean', 'accel_std', 'accel_mad',
            'accel_p85', 'speed_p25', 'jerk_mean', 'speed_min',
            'jerk_max', 'speed_median', 'speed_std', 'accel_max',
            'b-rate_min', 'jerk_p85', 'jerk_std', 'b-rate_p25',
            'jerk_min', 'accel_p75', 'jerk_p25', 'accel_mean',
            'speed_mad'
        ],
    },
}

classes = ['foot', 'bike', 'bus', 'car', 'metro']

# ── HELPER FUNCTIONS ──────────────────────────────────────────────────────────
def jaccard(set_a, set_b):
    """Compute Jaccard similarity between two sets."""
    if len(set_a) == 0 or len(set_b) == 0:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)

# ── COMPUTE OVERLAP METRICS PER CONFIGURATION ─────────────────────────────────
summary = []

for config_name, class_feats in feature_sets.items():
    # Convert lists to sets and deduplicate
    sets = {cls: set(class_feats[cls]) for cls in classes}

    print(f"\n{'=' * 75}")
    print(f"{config_name}")
    print('=' * 75)

    # Feature counts
    print('\nFeature counts:')
    for cls in classes:
        print(f"  {cls:<7}: {len(sets[cls]):>3}")

    # Pairwise Jaccard matrix
    print('\nPairwise Jaccard similarity:')
    print(f"  {'':<8}", end='')
    for cls in classes:
        print(f"{cls:>10}", end='')
    print()

    jaccards = []
    for c1 in classes:
        print(f"  {c1:<8}", end='')
        for c2 in classes:
            j = jaccard(sets[c1], sets[c2])
            print(f"{j:>10.3f}", end='')
            if c1 != c2 and classes.index(c1) < classes.index(c2):
                jaccards.append(j)
        print()

    mean_j = sum(jaccards) / len(jaccards)
    min_j  = min(jaccards)
    max_j  = max(jaccards)

    # Universal features (intersection of all 5)
    universal = set.intersection(*sets.values())

    # Total unique features (union of all 5)
    total_unique = set.union(*sets.values())

    # Per-class unique features
    print(f"\nUniversal features (in all 5 classes): {len(universal)}")
    for f in sorted(universal):
        print(f"  - {f}")

    print(f"\nClass-unique features (in only that class):")
    for cls in classes:
        others = set.union(*[sets[c] for c in classes if c != cls])
        unique = sets[cls] - others
        if unique:
            print(f"  {cls} ({len(unique)}): "
                  f"{', '.join(sorted(unique))}")

    print(f"\nSummary:")
    print(f"  Mean pairwise Jaccard: {mean_j:.3f}")
    print(f"  Min  pairwise Jaccard: {min_j:.3f}")
    print(f"  Max  pairwise Jaccard: {max_j:.3f}")
    print(f"  Universal features:    {len(universal)}")
    print(f"  Total unique features: {len(total_unique)}")

    summary.append({
        'Configuration':    config_name,
        'Mean Jaccard':     round(mean_j, 3),
        'Min Jaccard':      round(min_j, 3),
        'Max Jaccard':      round(max_j, 3),
        'Universal features': len(universal),
        'Total unique':     len(total_unique),
    })

# ── SUMMARY TABLE ─────────────────────────────────────────────────────────────
print('\n' + '=' * 75)
print('SUMMARY ACROSS ALL CONFIGURATIONS')
print('=' * 75)
df = pd.DataFrame(summary)
print(df.to_string(index=False))
df.to_csv('feature_overlap_summary.csv', index=False)
print('\nSaved: feature_overlap_summary.csv')