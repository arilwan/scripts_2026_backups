from scipy import stats
import numpy as np

# Ranks from Table (8 conditions x 4 methods)
# Columns: SFFS, MI, Boruta, Class-subspace
ranks = np.array([
    [3,   1,   2,   4  ],  # SMF2016 (fh, RF)
    [2,   1,   3,   4  ],  # SMF2016 (fh, XGB)
    [4,   1.5, 1.5, 3  ],  # SMF2016 (sh, RF)
    [4,   2.5, 2.5, 1  ],  # SMF2016 (sh, XGB)
    [1,   3,   2,   4  ],  # Geolife (fh, RF)
    [4,   2,   3,   1  ],  # Geolife (fh, XGB)
    [4,   1,   2,   3  ],  # Geolife (sh, RF)
    [4,   2,   3,   1  ],  # Geolife (sh, XGB)
])

n = ranks.shape[0]  # 8 conditions (blocks)
k = ranks.shape[1]  # 4 methods (treatments)

# Friedman chi-square statistic
rank_sums = ranks.sum(axis=0)
chi2 = (12 / (n * k * (k + 1))) * np.sum(rank_sums**2) - 3 * n * (k + 1)
df = k - 1
p_value = 1 - stats.chi2.cdf(chi2, df)

# Results
methods = ['SFFS', 'MI', 'Boruta', 'Class-subspace']
print("Average ranks:")
for m, r in zip(methods, rank_sums / n):
    print(f"  {m}: {r:.3f}")

print(f"\nFriedman Test Results:")
print(f"  Chi-square statistic : {chi2:.4f}")
print(f"  Degrees of freedom   : {df}")
print(f"  p-value              : {p_value:.4f}")

for alpha in [0.05, 0.10]:
    result = "Significant" if p_value < alpha else "Not significant"
    print(f"  alpha = {alpha}: {result} (p={p_value:.4f} {'<' if p_value < alpha else '>'} {alpha})")