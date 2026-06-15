import os  # os.chdir('statistical-test')
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


os.chdir('statistical-test') 
# ── DATA ──────────────────────────────────────────────────────────────────────
# ROC-AUC scores: rows = conditions, columns = methods
# Conditions: SMF2016-RF, SMF2016-XGB, Geolife-RF, Geolife-XGB
# Methods: SFFS, Boruta, MI, Class-Subspace

conditions = [
    'SMF2016 × RF',
    'SMF2016 × XGB',
    'Geolife × RF',
    'Geolife × XGB',
]

methods = ['SFFS', 'Boruta', 'MI', 'Class-Subspace']

scores = np.array([
    # SFFS      Boruta     MI         Class-Subspace
    [0.7806,   0.7746,   0.7654,   0.7514],   # SMF2016 RF
    [0.7820,   0.7656,   0.7687,   0.7884],   # SMF2016 XGB
    [0.8805,   0.8921,   0.8907,   0.8847],   # Geolife RF
    [0.8818,   0.8930,   0.8924,   0.8948],   # Geolife XGB
])

N = scores.shape[0]  # number of conditions = 4
k = scores.shape[1]  # number of methods = 4

# ── STEP 1: RANK ──────────────────────────────────────────────────────────────
# Rank methods per condition (rank 1 = best = highest ROC-AUC)
ranks = np.zeros_like(scores)
for i in range(N):
    # scipy rankdata gives rank 1 to smallest — we want rank 1 to largest
    ranks[i] = stats.rankdata(-scores[i])  # negate for descending order

print("=" * 60)
print("ROC-AUC SCORES AND RANKS")
print("=" * 60)
df_scores = pd.DataFrame(scores, index=conditions, columns=methods)
df_ranks  = pd.DataFrame(ranks,  index=conditions, columns=methods)

print("\nScores:")
print(df_scores.round(4).to_string())
print("\nRanks:")
print(df_ranks.to_string())

# Average ranks
avg_ranks = ranks.mean(axis=0)
print("\nAverage ranks:")
for m, r in zip(methods, avg_ranks):
    print(f"  {m}: {r:.4f}")

# ── STEP 2: FRIEDMAN TEST ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("FRIEDMAN TEST")
print("=" * 60)

# Chi-squared statistic (Friedman 1937)
chi2_F = (12 * N) / (k * (k + 1)) * (
    np.sum(avg_ranks ** 2) - (k * (k + 1) ** 2) / 4
)

# Iman-Davenport F statistic (better, less conservative)
F_F = ((N - 1) * chi2_F) / (N * (k - 1) - chi2_F)

# Degrees of freedom
df1 = k - 1
df2 = (k - 1) * (N - 1)

# p-value from F distribution
p_value = 1 - stats.f.cdf(F_F, df1, df2)

# Critical value at alpha=0.05
f_critical = stats.f.ppf(0.95, df1, df2)

print(f"\nN (conditions): {N}")
print(f"k (methods):    {k}")
print(f"\nFriedman chi2_F statistic: {chi2_F:.4f}")
print(f"Iman-Davenport F_F statistic: {F_F:.4f}")
print(f"Degrees of freedom: ({df1}, {df2})")
print(f"F critical value (alpha=0.05): {f_critical:.4f}")
print(f"p-value: {p_value:.4f}")

if p_value < 0.05:
    print("\n✅ REJECT null hypothesis (p < 0.05)")
    print("   At least one method performs significantly differently.")
else:
    print("\n❌ FAIL TO REJECT null hypothesis (p >= 0.05)")
    print("   No significant difference detected among methods.")
    print("   NOTE: Low power expected with N=4 conditions.")

# ── STEP 3: BONFERRONI-DUNN POST-HOC TEST ────────────────────────────────────
print("\n" + "=" * 60)
print("BONFERRONI-DUNN POST-HOC TEST")
print("(Class-Subspace as control)")
print("=" * 60)

# Standard error
SE = np.sqrt((k * (k + 1)) / (6 * N))
print(f"\nStandard Error (SE): {SE:.4f}")

# Control method index
control_idx  = methods.index('Class-Subspace')
control_rank = avg_ranks[control_idx]
print(f"Control method: Class-Subspace (avg rank = {control_rank:.4f})")

# Critical value from Table 5(b) in Demsar (2006)
# For k=4 classifiers (including control), alpha=0.05: q=2.394
q_alpha = 2.394  # from Demsar Table 5(b), k=4, alpha=0.05
CD = q_alpha * SE

print(f"\nCritical value q(alpha=0.05, k={k}): {q_alpha}")
print(f"Critical Difference (CD): {CD:.4f}")

print("\nPairwise comparisons (Class-Subspace vs each baseline):")
print(f"{'Method':<20} {'Avg Rank':<12} {'|Rank Diff|':<15} "
      f"{'z':<10} {'Significant'}")
print("-" * 65)

results = []
for i, method in enumerate(methods):
    if method == 'Class-Subspace':
        continue
    rank_diff = abs(control_rank - avg_ranks[i])
    z = rank_diff / SE
    significant = rank_diff > CD
    results.append({
        'method': method,
        'avg_rank': avg_ranks[i],
        'rank_diff': rank_diff,
        'z': z,
        'significant': significant,
    })
    sig_str = "Yes ✅" if significant else "No ❌"
    print(f"{method:<20} {avg_ranks[i]:<12.4f} {rank_diff:<15.4f} "
          f"{z:<10.4f} {sig_str}")

print(f"\nCD = {CD:.4f}: methods with |rank diff| > CD are "
      f"significantly different from Class-Subspace")

# ── STEP 4: CD DIAGRAM ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("GENERATING CD DIAGRAM")
print("=" * 60)

fig, ax = plt.subplots(figsize=(10, 3))
ax.set_xlim(k + 0.5, 0.5)  # reversed axis — best rank (1) on right
ax.set_ylim(-1, 2)
ax.set_xlabel('Average Rank', fontsize=12)
ax.set_title(
    f'Critical Difference Diagram\n'
    f'Friedman test: $F_F$={F_F:.3f}, p={p_value:.3f} | '
    f'Bonferroni-Dunn CD={CD:.3f} (α=0.05)',
    fontsize=11
)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False)
ax.spines['bottom'].set_visible(False)
ax.yaxis.set_visible(False)

# Draw main axis line
ax.axhline(y=1, color='black', linewidth=1.5)

# Draw tick marks
for i in range(1, k + 1):
    ax.plot([i, i], [0.95, 1.05], color='black', linewidth=1.5)
    ax.text(i, 0.80, str(i), ha='center', va='top', fontsize=10)

# Plot method ranks
y_positions = {
    'SFFS':            1.5,
    'Boruta':          1.7,
    'MI':              1.3,
    'Class-Subspace':  1.9,
}

colors = {
    'SFFS':            '#2196F3',   # blue
    'Boruta':          '#FF9800',   # orange
    'MI':              '#4CAF50',   # green
    'Class-Subspace':  '#F44336',   # red — control
}

for method, avg_rank in zip(methods, avg_ranks):
    y   = y_positions[method]
    col = colors[method]

    # Vertical line from axis to label
    ax.plot([avg_rank, avg_rank], [1.0, y - 0.05],
            color=col, linewidth=1.5, linestyle='--', alpha=0.7)

    # Dot on axis
    ax.plot(avg_rank, 1.0, 'o', color=col, markersize=8, zorder=5)

    # Label
    fontweight = 'bold' if method == 'Class-Subspace' else 'normal'
    ax.text(avg_rank, y, method,
            ha='center', va='bottom',
            fontsize=10, color=col, fontweight=fontweight)

# Draw CD bar centred on Class-Subspace
cd_left  = control_rank - CD / 2
cd_right = control_rank + CD / 2
ax.plot([cd_left, cd_right], [1.0, 1.0],
        color='black', linewidth=6, alpha=0.2,
        solid_capstyle='butt', label=f'CD = {CD:.3f}')
ax.text((cd_left + cd_right) / 2, 1.12,
        f'CD={CD:.3f}', ha='center', fontsize=9, color='gray')

# Legend
legend_elements = [
    mpatches.Patch(color=colors[m], label=m) for m in methods
]
ax.legend(handles=legend_elements,
          loc='lower right', fontsize=9, framealpha=0.8)

plt.tight_layout()
plt.savefig('cd_diagram.png', dpi=150, bbox_inches='tight')
plt.savefig('cd_diagram.pdf', bbox_inches='tight')
print("CD diagram saved: cd_diagram.png and cd_diagram.pdf")

# ── STEP 5: SAVE RESULTS ──────────────────────────────────────────────────────
with open('friedman_results.txt', 'w') as f:
    f.write("FRIEDMAN TEST RESULTS\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"N (conditions): {N}\n")
    f.write(f"k (methods):    {k}\n")
    f.write(f"Metric:         ROC-AUC (weighted average)\n\n")
    f.write("ROC-AUC Scores:\n")
    f.write(df_scores.round(4).to_string() + "\n\n")
    f.write("Ranks:\n")
    f.write(df_ranks.to_string() + "\n\n")
    f.write("Average Ranks:\n")
    for m, r in zip(methods, avg_ranks):
        f.write(f"  {m}: {r:.4f}\n")
    f.write(f"\nFriedman chi2_F: {chi2_F:.4f}\n")
    f.write(f"Iman-Davenport F_F: {F_F:.4f}\n")
    f.write(f"Degrees of freedom: ({df1}, {df2})\n")
    f.write(f"F critical (alpha=0.05): {f_critical:.4f}\n")
    f.write(f"p-value: {p_value:.4f}\n")
    f.write(f"Reject H0: {p_value < 0.05}\n\n")
    f.write("Bonferroni-Dunn Post-hoc (control: Class-Subspace):\n")
    f.write(f"SE = {SE:.4f}\n")
    f.write(f"CD = {CD:.4f}\n\n")
    for r in results:
        f.write(f"  CS vs {r['method']}: "
                f"|diff|={r['rank_diff']:.4f}, "
                f"z={r['z']:.4f}, "
                f"significant={r['significant']}\n")

print("Results saved: friedman_results.txt")
print("\nDone.")