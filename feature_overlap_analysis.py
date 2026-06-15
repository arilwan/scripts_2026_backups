import os
from itertools import combinations
import pandas as pd

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
configurations = [
    ('SMF2016', 'first_half',  'RF'),
    ('SMF2016', 'first_half',  'XGB'),
    ('SMF2016', 'second_half', 'RF'),
    ('SMF2016', 'second_half', 'XGB'),
    ('Geolife', 'first_half',  'RF'),
    ('Geolife', 'first_half',  'XGB'),
    ('Geolife', 'second_half', 'RF'),
    ('Geolife', 'second_half', 'XGB'),
]

classes = ['foot', 'bike', 'bus', 'car', 'metro']

# ── LOAD FEATURES ─────────────────────────────────────────────────────────────
def load_features(filepath):
    """Load feature names from txt file, skipping header lines."""
    with open(filepath) as f:
        lines = [line.strip() for line in f
                  if line.strip() and not line.startswith('#')]
    # Skip header lines (those containing colons or 'Dataset')
    feats = [line for line in lines
              if ':' not in line and 'Dataset' not in line]
    return set(feats)

# ── COMPUTE OVERLAP METRICS ───────────────────────────────────────────────────
def jaccard(set_a, set_b):
    if len(set_a) == 0 or len(set_b) == 0:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)

all_results = []

for dataset, half, clf in configurations:
    feature_sets = {}
    for cls in classes:
        filepath = (f'new_splits/{dataset}/{half}/{clf}/'
                    f'class_subspace/features_{cls}.txt')
        if os.path.exists(filepath):
            feature_sets[cls] = load_features(filepath)

    if len(feature_sets) < 5:
        print(f"Skipping {dataset} {half} {clf}: incomplete data")
        continue

    print(f"\n{'='*70}")
    print(f"{dataset} | {half} | {clf}")
    print('='*70)

    # Feature counts
    print(f"\nClass-specific feature counts:")
    for cls in classes:
        print(f"  {cls}: {len(feature_sets[cls])}")

    # Pairwise Jaccard similarity
    print(f"\nPairwise Jaccard similarity:")
    print(f"  {'':<8}", end='')
    for cls in classes:
        print(f"{cls:>8}", end='')
    print()

    jaccards = []
    for c1 in classes:
        print(f"  {c1:<8}", end='')
        for c2 in classes:
            j = jaccard(feature_sets[c1], feature_sets[c2])
            print(f"{j:>8.2f}", end='')
            if c1 != c2 and classes.index(c1) < classes.index(c2):
                jaccards.append(j)
        print()

    mean_jaccard = sum(jaccards) / len(jaccards)
    max_jaccard  = max(jaccards)
    min_jaccard  = min(jaccards)

    # Universal features (in all 5)
    universal = set.intersection(*feature_sets.values())
    print(f"\nUniversal features (in all 5 classes): "
          f"{len(universal)}")
    for f in sorted(universal):
        print(f"  - {f}")

    # Union of all features
    union = set.union(*feature_sets.values())
    print(f"\nTotal unique features used: {len(union)}")

    # Class-unique features (in exactly one class)
    unique_per_class = {}
    for cls in classes:
        others = set.union(*[feature_sets[c]
                              for c in classes if c != cls])
        unique = feature_sets[cls] - others
        unique_per_class[cls] = unique
        if unique:
            print(f"  Unique to {cls} ({len(unique)}): "
                  f"{', '.join(sorted(unique))}")

    print(f"\nSummary:")
    print(f"  Mean pairwise Jaccard:  {mean_jaccard:.3f}")
    print(f"  Min pairwise Jaccard:   {min_jaccard:.3f}")
    print(f"  Max pairwise Jaccard:   {max_jaccard:.3f}")
    print(f"  Universal features:     {len(universal)}")
    print(f"  Total unique features:  {len(union)}")

    all_results.append({
        'Dataset':    dataset,
        'Split':      half,
        'Classifier': clf,
        'Mean Jaccard':       round(mean_jaccard, 3),
        'Min Jaccard':        round(min_jaccard, 3),
        'Max Jaccard':        round(max_jaccard, 3),
        'Universal features': len(universal),
        'Total unique':       len(union),
    })

# ── SUMMARY TABLE ─────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('SUMMARY ACROSS ALL CONFIGURATIONS')
print('='*70)
df = pd.DataFrame(all_results)
print(df.to_string(index=False))
df.to_csv('feature_overlap_summary.csv', index=False)
print('\nSaved: feature_overlap_summary.csv')