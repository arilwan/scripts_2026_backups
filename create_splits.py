import joblib
import numpy as np
import os

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
datasets = {
    'SMF2016': 'data/features-instances.pkl',
    'Geolife': 'data/combined-geo.pkl',
}

os.makedirs('data/splits', exist_ok=True)

for dataset_name, filepath in datasets.items():
    print(f"\nProcessing {dataset_name}...")

    # Load original split
    with open(filepath, 'rb') as f:
        X_train, X_test, Y_train, Y_test = joblib.load(f)

    print(f"  Original train: {len(Y_train)}, test: {len(Y_test)}")

    # ── RECONSTRUCT FULL TIMELINE ──────────────────────────────────────────
    X_full = np.concatenate([X_train, X_test], axis=0)
    Y_full = np.concatenate([Y_train, Y_test], axis=0)
    N_total = len(Y_full)
    midpoint = N_total // 2

    print(f"  Total instances: {N_total}, midpoint: {midpoint}")

    # ── FIRST HALF ─────────────────────────────────────────────────────────
    X_half1 = X_full[:midpoint]
    Y_half1 = Y_full[:midpoint]

    split1_train_end = int(len(Y_half1) * 0.8)
    X_train_h1 = X_half1[:split1_train_end]
    Y_train_h1 = Y_half1[:split1_train_end]
    X_test_h1  = X_half1[split1_train_end:]
    Y_test_h1  = Y_half1[split1_train_end:]

    print(f"  First half  → train: {len(Y_train_h1)}, "
          f"test: {len(Y_test_h1)}")

    # ── SECOND HALF ────────────────────────────────────────────────────────
    X_half2 = X_full[midpoint:]
    Y_half2 = Y_full[midpoint:]

    split2_train_end = int(len(Y_half2) * 0.8)
    X_train_h2 = X_half2[:split2_train_end]
    Y_train_h2 = Y_half2[:split2_train_end]
    X_test_h2  = X_half2[split2_train_end:]
    Y_test_h2  = Y_half2[split2_train_end:]

    print(f"  Second half → train: {len(Y_train_h2)}, "
          f"test: {len(Y_test_h2)}")

    # ── SAVE ───────────────────────────────────────────────────────────────
    path_h1 = f'data/splits/{dataset_name}_first_half.pkl'
    path_h2 = f'data/splits/{dataset_name}_second_half.pkl'

    with open(path_h1, 'wb') as f:
        joblib.dump((X_train_h1, X_test_h1,
                     Y_train_h1, Y_test_h1), f)
    print(f"  Saved: {path_h1}")

    with open(path_h2, 'wb') as f:
        joblib.dump((X_train_h2, X_test_h2,
                     Y_train_h2, Y_test_h2), f)
    print(f"  Saved: {path_h2}")

    # ── VERIFY CLASS DISTRIBUTION ──────────────────────────────────────────
    label_names = {0:'foot', 1:'bike', 2:'bus', 3:'car', 4:'metro'}
    print(f"\n  Class distribution:")
    print(f"  {'Class':<10} {'Original':<12} "
          f"{'Half1-Train':<14} {'Half1-Test':<12} "
          f"{'Half2-Train':<14} {'Half2-Test':<12}")
    for label in sorted(np.unique(Y_full)):
        name = label_names.get(label, str(label))
        orig  = np.sum(Y_train == label) + np.sum(Y_test == label)
        h1_tr = np.sum(Y_train_h1 == label)
        h1_te = np.sum(Y_test_h1  == label)
        h2_tr = np.sum(Y_train_h2 == label)
        h2_te = np.sum(Y_test_h2  == label)
        print(f"  {name:<10} {orig:<12} {h1_tr:<14} "
              f"{h1_te:<12} {h2_tr:<14} {h2_te:<12}")

print("\nAll splits saved successfully.")