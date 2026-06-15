import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import os 

# ── CONFIGURE PATHS ────────────────────────────────────────────────────────────
# For each dataset/classifier, provide:
#   - predictions.csv  (columns: true_label, prediction)
#   - predict-proba.npy (shape: n_instances x n_classes)

# -- change dir --
os.chdir('SMF2016/class-subspace/predictions')

COMPARISONS = {
    "SMF2016_RF": {
        "class_subspace": {
            "pred": "smf2016-rf-subspace-predictions.csv",
            "prob": "smf2016-rf-subspace-predict-proba.npy",
        },
        "sffs_chosen": {
            "pred": "smf2016-rf-sffs-predictions.csv",
            "prob": "smf2016-rf-sffs-predict-proba.npy",
        },
        "combined": {
            "pred": "smf2016-rf-combined-predictions.csv",
            "prob": "smf2016-rf-combined-predict-proba.npy",
        },
    },
    "SMF2016_XGB": {
        "class_subspace": {
            "pred": "smf2016-xgb-subspace-predictions.csv",
            "prob": "smf2016-xgb-subspace-predict-proba.npy",
        },
        "sffs_chosen": {
            "pred": "smf2016-xgb-sffs-predictions.csv",
            "prob": "smf2016-xgb-sffs-predict-proba.npy",
        },
        "combined": {
            "pred": "smf2016-xgb-combined-predictions.csv",
            "prob": "smf2016-xgb-combined-predict-proba.npy",
        },
    },
    "Geolife_RF": {
        "class_subspace": {
            "pred": "geolife-rf-subspace-predictions.csv",
            "prob": "geolife-rf-subspace-predict-proba.npy",
        },
        "sffs_chosen": {
            "pred": "geolife-rf-sffs-predictions.csv",
            "prob": "geolife-rf-sffs-predict-proba.npy",
        },
        "combined": {
            "pred": "geolife-rf-comnibed-predictions.csv",
            "prob": "geolife-rf-combined-predict-proba.npy",
        },
    },
    "Geolife_XGB": {
        "class_subspace": {
            "pred": "geolife-xgb-subspace-predictions.csv",
            "prob": "geolife-xgb-subspace-predict-proba.npy",
        },
        "sffs_chosen": {
            "pred": "geolife-xgb-sffs-predictions.csv",
            "prob": "geolife-xgb-sffs-predict-proba.npy",
        },
        "combined": {
            "pred": "geolife-xgb-combined-predictions.csv",
            "prob": "geolife-xgb-combined-predict-proba.npy",
        },
    },
}
# ──────────────────────────────────────────────────────────────────────────────


def bootstrap_ci_auc(y_true, prob_a, prob_b, n_bootstrap=10000, ci=95):
    """Bootstrap CI on weighted ROC-AUC difference (A - B)."""
    n = len(y_true)
    diffs = []
    rng = np.random.default_rng(42)

    # Observed AUC on full data
    auc_a_full = roc_auc_score(y_true, prob_a,
                                multi_class='ovr', average='weighted')
    auc_b_full = roc_auc_score(y_true, prob_b,
                                multi_class='ovr', average='weighted')
    observed_diff = auc_a_full - auc_b_full

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]

        # Skip bootstrap sample if any class is missing (rare but possible)
        if len(np.unique(yt)) < len(np.unique(y_true)):
            continue

        auc_a = roc_auc_score(yt, prob_a[idx],
                               multi_class='ovr', average='weighted')
        auc_b = roc_auc_score(yt, prob_b[idx],
                               multi_class='ovr', average='weighted')
        diffs.append(auc_a - auc_b)

    lower = np.percentile(diffs, (100 - ci) / 2)
    upper = np.percentile(diffs, 100 - (100 - ci) / 2)

    return {
        "AUC_class_subspace":           round(auc_a_full, 4),
        "AUC_baseline":                 round(auc_b_full, 4),
        "observed_AUC_diff (CS - Base)": round(observed_diff, 4),
        f"CI_lower ({ci}%)":            round(lower, 4),
        f"CI_upper ({ci}%)":            round(upper, 4),
        "CI excludes 0 (significant)":  not (lower <= 0 <= upper),
    }


# ── RUN ───────────────────────────────────────────────────────────────────────
all_results = []

for dataset_clf, paths in COMPARISONS.items():
    print(f"\nProcessing: {dataset_clf}")

    # Load true labels and probability scores
    cs_pred = pd.read_csv(paths["class_subspace"]["pred"])
    y_true  = cs_pred["true_label"].values

    prob_cs = np.load(paths["class_subspace"]["prob"])
    prob_sf = np.load(paths["sffs_chosen"]["prob"])
    prob_co = np.load(paths["combined"]["prob"])

    for (prob_b, label_b) in [(prob_sf, "SFFS"), (prob_co, "Combined")]:
        print(f"  Running bootstrap: Class-Subspace vs {label_b} ...")

        result = bootstrap_ci_auc(y_true, prob_cs, prob_b)

        row = {
            "Dataset/Classifier": dataset_clf,
            "Comparison": f"CS vs {label_b}",
            **result,
        }
        all_results.append(row)

        print(f"  AUC_CS={result['AUC_class_subspace']} | "
              f"AUC_{label_b}={result['AUC_baseline']} | "
              f"diff={result['observed_AUC_diff (CS - Base)']} | "
              f"95%CI [{result['CI_lower (95%)']}, {result['CI_upper (95%)']}] | "
              f"Significant: {result['CI excludes 0 (significant)']}")

# ── SAVE ──────────────────────────────────────────────────────────────────────
results_df = pd.DataFrame(all_results)
results_df.to_csv("statistical_tests_auc_results.csv", index=False)
print("\nResults saved to statistical_tests_auc_results.csv")