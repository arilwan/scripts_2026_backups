import pandas as pd
import numpy as np
from scipy.stats import chi2
from statsmodels.stats.contingency_tables import mcnemar
import os

# -- change dir --
os.chdir('SMF2016/class-subspace/predictions')

# ── CONFIGURE THESE PATHS ──────────────────────────────────────────────────────
# For each dataset and classifier, provide paths to the three prediction CSVs.
# Each CSV must have columns: true_label, prediction

COMPARISONS = {
    "SMF2016_XGB": {
        "class_subspace": "smf2016-xgb-subspace-predictions.csv",
        "sffs_chosen":    "smf2016-xgb-sffs-predictions.csv",
        "combined":       "smf2016-xgb-combined-predictions.csv",
    },
    "SMF2016_RF": {
        "class_subspace": "smf2016-rf-subspace-predictions.csv",
        "sffs_chosen":    "smf2016-rf-sffs-predictions.csv",
        "combined":       "smf2016-rf-combined-predictions.csv",
    },
    "Geolife_XGB": {
        "class_subspace": "geolife-xgb-subspace-predictions.csv",
        "sffs_chosen":    "geolife-xgb-sffs-predictions.csv",
        "combined":       "geolife-xgb-combined-predictions.csv",
    },
    "Geolife_RF": {
        "class_subspace": "geolife-rf-subspace-predictions.csv",
        "sffs_chosen":    "geolife-rf-sffs-predictions.csv",
        "combined":       "geolife-rf-combined-predictions.csv",
    },
}
# ──────────────────────────────────────────────────────────────────────────────


def run_mcnemar(y_true, pred_a, pred_b, label_a, label_b):
    """McNemar's test between two sets of predictions."""
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)

    # Contingency table
    # b: A correct, B wrong | c: A wrong, B correct
    b = np.sum(correct_a & ~correct_b)
    c = np.sum(~correct_a & correct_b)

    table = np.array([[np.sum(correct_a & correct_b), b],
                      [c, np.sum(~correct_a & ~correct_b)]])

    result = mcnemar(table, exact=False, correction=True)
    return {
        "comparison": f"{label_a} vs {label_b}",
        "b (A right, B wrong)": b,
        "c (A wrong, B right)": c,
        "chi2_stat": round(result.statistic, 4),
        "p_value": round(result.pvalue, 4),
        "significant (p<0.05)": result.pvalue < 0.05,
    }


def bootstrap_ci(y_true, pred_a, pred_b, n_bootstrap=10000, ci=95):
    """Bootstrap confidence interval on accuracy difference (A - B)."""
    n = len(y_true)
    diffs = []
    rng = np.random.default_rng(42)

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        acc_a = np.mean(pred_a[idx] == y_true[idx])
        acc_b = np.mean(pred_b[idx] == y_true[idx])
        diffs.append(acc_a - acc_b)

    lower = np.percentile(diffs, (100 - ci) / 2)
    upper = np.percentile(diffs, 100 - (100 - ci) / 2)
    observed_diff = np.mean(pred_a == y_true) - np.mean(pred_b == y_true)

    return {
        "observed_diff (A - B)": round(observed_diff, 4),
        f"CI_lower ({ci}%)": round(lower, 4),
        f"CI_upper ({ci}%)": round(upper, 4),
        "CI excludes 0 (significant)": not (lower <= 0 <= upper),
    }


# ── RUN TESTS ─────────────────────────────────────────────────────────────────
all_results = []

for dataset_clf, paths in COMPARISONS.items():
    print(f"\nProcessing: {dataset_clf}")

    # Load files
    cs  = pd.read_csv(paths["class_subspace"])
    sf  = pd.read_csv(paths["sffs_chosen"])
    co  = pd.read_csv(paths["combined"])

    y_true = cs["true_label"].values
    pred_cs = cs["prediction"].values
    pred_sf = sf["prediction"].values
    pred_co = co["prediction"].values

    for (pred_b, label_b) in [(pred_sf, "SFFS"), (pred_co, "Combined")]:

        mcn = run_mcnemar(y_true, pred_cs, pred_b,
                          "Class-Subspace", label_b)
        bci = bootstrap_ci(y_true, pred_cs, pred_b)

        row = {
            "Dataset/Classifier": dataset_clf,
            **mcn,
            **bci,
        }
        all_results.append(row)
        print(f"  {mcn['comparison']}: p={mcn['p_value']} | "
              f"diff={bci['observed_diff (A - B)']} "
              f"95%CI [{bci['CI_lower (95%)']}, {bci['CI_upper (95%)']}]")

# ── SAVE RESULTS ──────────────────────────────────────────────────────────────
results_df = pd.DataFrame(all_results)
results_df.to_csv("statistical_tests_results.csv", index=False)
print("\nResults saved to statistical_tests_results.csv")