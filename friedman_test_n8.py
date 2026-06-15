import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib as mpl

os.chdir("new_splits")
# ── SPRINGER SETTINGS ─────────────────────────────────────────────────────────
mpl.rcParams.update({
    'font.family':      'serif',
    'font.serif':       ['Times New Roman', 'DejaVu Serif'],
    'font.size':        9,
    'axes.titlesize':   9,
    'text.usetex':      False,
    'mathtext.fontset': 'cm',
    'figure.dpi':       300,
    'savefig.dpi':      300,
})

# ── DATA ──────────────────────────────────────────────────────────────────────
conditions = [
    'SMF2016 $\\times$ fh $\\times$ RF',
    'SMF2016 $\\times$ fh $\\times$ XGB',
    'SMF2016 $\\times$ sh $\\times$ RF',
    'SMF2016 $\\times$ sh $\\times$ XGB',
    'Geolife $\\times$ fh $\\times$ RF',
    'Geolife $\\times$ fh $\\times$ XGB',
    'Geolife $\\times$ sh $\\times$ RF',
    'Geolife $\\times$ sh $\\times$ XGB',
]

# Plain text version for print output
conditions_plain = [
    'SMF2016 x fh x RF',
    'SMF2016 x fh x XGB',
    'SMF2016 x sh x RF',
    'SMF2016 x sh x XGB',
    'Geolife x fh x RF',
    'Geolife x fh x XGB',
    'Geolife x sh x RF',
    'Geolife x sh x XGB',
]

methods = ['SFFS', 'MI', 'Boruta', 'Class-Subspace']

scores = np.array([
    # SFFS          MI              Boruta          CS
    [0.8125941898,  0.8245467309,   0.8228327235,   0.8105306721],
    [0.7942179534,  0.7958376501,   0.7914907546,   0.7765935128],
    [0.8233840595,  0.8381970721,   0.8381970721,   0.8335512107],
    [0.8331058525,  0.8400456708,   0.8400456708,   0.8466761131],
    [0.9413027365,  0.9407546692,   0.9411102723,   0.9372633476],
    [0.9392976598,  0.9396146960,   0.9394238311,   0.9415878989],
    [0.8575755955,  0.8602292005,   0.8602135331,   0.8598521623],
    [0.8617052095,  0.8681471909,   0.8671736849,   0.8711064694],
])

N = scores.shape[0]  # 8 conditions
k = scores.shape[1]  # 4 methods

# ── STEP 1: RANK ──────────────────────────────────────────────────────────────
ranks = np.zeros_like(scores)
for i in range(N):
    ranks[i] = stats.rankdata(-scores[i])  # rank 1 = best

avg_ranks = ranks.mean(axis=0)

print("=" * 65)
print("ROC-AUC SCORES AND RANKS (N=8 new split conditions)")
print("=" * 65)

df_scores = pd.DataFrame(
    scores, index=conditions_plain, columns=methods)
df_ranks  = pd.DataFrame(
    ranks,  index=conditions_plain, columns=methods)

print("\nScores:")
print(df_scores.round(4).to_string())
print("\nRanks (1=best):")
print(df_ranks.to_string())
print("\nAverage ranks:")
for m, r in zip(methods, avg_ranks):
    print(f"  {m:<20}: {r:.4f}")

# ── STEP 2: FRIEDMAN TEST ─────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("FRIEDMAN TEST")
print("=" * 65)

chi2_F = (12 * N) / (k * (k + 1)) * (
    np.sum(avg_ranks ** 2) - (k * (k + 1) ** 2) / 4
)

F_F = ((N - 1) * chi2_F) / (N * (k - 1) - chi2_F)

df1 = k - 1
df2 = (k - 1) * (N - 1)

p_value    = 1 - stats.f.cdf(F_F, df1, df2)
f_critical = stats.f.ppf(0.95, df1, df2)

print(f"\nN (conditions): {N}")
print(f"k (methods):    {k}")
print(f"\nFriedman chi2_F:              {chi2_F:.4f}")
print(f"Iman-Davenport F_F:           {F_F:.4f}")
print(f"Degrees of freedom:           ({df1}, {df2})")
print(f"F critical value (a=0.05):    {f_critical:.4f}")
print(f"p-value:                      {p_value:.4f}")

if p_value < 0.05:
    print("\n✅ REJECT null hypothesis (p < 0.05)")
    print("   At least one method performs significantly differently.")
else:
    print("\n❌ FAIL TO REJECT null hypothesis (p >= 0.05)")
    print("   No significant difference detected among methods.")

# ── STEP 3: BONFERRONI-DUNN POST-HOC ─────────────────────────────────────────
print("\n" + "=" * 65)
print("BONFERRONI-DUNN POST-HOC")
print("(Class-Subspace as control)")
print("=" * 65)

SE = np.sqrt((k * (k + 1)) / (6 * N))

# From Demsar (2006) Table 5(b): k=4, alpha=0.05
q_alpha = 2.394
CD      = q_alpha * SE

control_idx  = methods.index('Class-Subspace')
control_rank = avg_ranks[control_idx]

print(f"\nSE:      {SE:.4f}")
print(f"q_alpha: {q_alpha} (Demsar Table 5b, k=4, a=0.05)")
print(f"CD:      {CD:.4f}")
print(f"Control: Class-Subspace (avg rank = {control_rank:.4f})")

print(f"\n{'Method':<20} {'Avg Rank':<12} "
      f"{'|Rank Diff|':<14} {'z':<10} {'Significant'}")
print("-" * 65)

posthoc = []
for i, method in enumerate(methods):
    if method == 'Class-Subspace':
        continue
    diff = abs(control_rank - avg_ranks[i])
    z    = diff / SE
    sig  = diff > CD
    posthoc.append({
        'method': method,
        'avg_rank': avg_ranks[i],
        'diff': diff,
        'z': z,
        'sig': sig,
    })
    print(f"{method:<20} {avg_ranks[i]:<12.4f} "
          f"{diff:<14.4f} {z:<10.4f} "
          f"{'Yes ✅' if sig else 'No ❌'}")

print(f"\nCD = {CD:.4f}")

# ── STEP 4: SAVE RESULTS ──────────────────────────────────────────────────────
with open('friedman_results_n8.txt', 'w') as f:
    f.write("FRIEDMAN TEST — N=8 NEW SPLIT CONDITIONS\n")
    f.write("=" * 65 + "\n\n")
    f.write(f"N: {N}\nk: {k}\nMetric: ROC-AUC (weighted)\n\n")
    f.write("Scores:\n")
    f.write(df_scores.round(4).to_string() + "\n\n")
    f.write("Ranks:\n")
    f.write(df_ranks.to_string() + "\n\n")
    f.write("Average Ranks:\n")
    for m, r in zip(methods, avg_ranks):
        f.write(f"  {m}: {r:.4f}\n")
    f.write(f"\nchi2_F:      {chi2_F:.4f}\n")
    f.write(f"F_F:         {F_F:.4f}\n")
    f.write(f"df:          ({df1}, {df2})\n")
    f.write(f"F_critical:  {f_critical:.4f}\n")
    f.write(f"p-value:     {p_value:.4f}\n")
    f.write(f"Reject H0:   {p_value < 0.05}\n\n")
    f.write("Bonferroni-Dunn (control: Class-Subspace):\n")
    f.write(f"SE = {SE:.4f}\n")
    f.write(f"CD = {CD:.4f}\n\n")
    for r in posthoc:
        f.write(f"  CS vs {r['method']}: "
                f"|diff|={r['diff']:.4f}, "
                f"z={r['z']:.4f}, "
                f"sig={r['sig']}\n")

print("\nSaved: friedman_results_n8.txt")

# ── STEP 5: RANKING TABLE (for manuscript) ────────────────────────────────────
print("\n" + "=" * 65)
print("MANUSCRIPT RANKING TABLE")
print("=" * 65)

# Clean condition labels for table
conditions_table = [
    'SMF2016 (1st half, RF)',
    'SMF2016 (1st half, XGB)',
    'SMF2016 (2nd half, RF)',
    'SMF2016 (2nd half, XGB)',
    'Geolife (1st half, RF)',
    'Geolife (1st half, XGB)',
    'Geolife (2nd half, RF)',
    'Geolife (2nd half, XGB)',
]

print(f"\n{'Condition':<28} "
      f"{'SFFS':^18} {'MI':^18} "
      f"{'Boruta':^18} {'CS':^18}")
print("-" * 100)

for i, cond in enumerate(conditions_table):
    row = ""
    for j in range(k):
        score = scores[i, j]
        rank  = int(ranks[i, j]) if ranks[i, j] == int(ranks[i, j]) \
                else ranks[i, j]
        row  += f"{score:.4f} ({rank})    "
    print(f"{cond:<28} {row}")

print(f"\n{'Average rank':<28} "
      + "    ".join([f"{r:.2f}{'':>14}" for r in avg_ranks]))

# ── STEP 6: CD DIAGRAM ────────────────────────────────────────────────────────
print("\nGenerating CD diagram...")

colors = {
    'SFFS':           '#2166AC',
    'MI':             '#4DAC26',
    'Boruta':         '#E08214',
    'Class-Subspace': '#D6604D',
}

# Determine left/right placement
median_rank  = (1 + k) / 2
left_methods  = sorted(
    [m for m, r in zip(methods, avg_ranks) if r > median_rank],
    key=lambda m: avg_ranks[methods.index(m)], reverse=True)
right_methods = sorted(
    [m for m, r in zip(methods, avg_ranks) if r <= median_rank],
    key=lambda m: avg_ranks[methods.index(m)])

fig, ax = plt.subplots(figsize=(8.5, 3.0))
ax.set_xlim(k + 0.5, 0.5)
ax.set_ylim(-0.65, 2.4)
ax.axis('off')

axis_y        = 0.5
label_x_left  = k + 0.4
label_x_right = 0.6

# Axis
ax.plot([k + 0.4, 0.6], [axis_y, axis_y],
        color='black', linewidth=1.8, zorder=1)

# Ticks
for r in np.arange(1, k + 1, 0.5):
    h = 0.04 if r % 1 != 0 else 0.08
    ax.plot([r, r], [axis_y - h, axis_y + h],
            color='black', linewidth=1.2, zorder=2)
for r in range(1, k + 1):
    ax.text(r, axis_y + 0.12, str(r),
            ha='center', va='bottom', fontsize=9)

ax.text((1 + k) / 2, axis_y - 0.20,
        'Average Rank',
        ha='center', va='top', fontsize=9)

# CD bracket below axis
cd_lo     = control_rank - CD / 2
cd_hi     = control_rank + CD / 2
bracket_y = axis_y - 0.35

ax.annotate('',
            xy=(cd_lo, bracket_y),
            xytext=(cd_hi, bracket_y),
            arrowprops=dict(
                arrowstyle='<->',
                color='#555555',
                lw=1.0,
                mutation_scale=7))
for x in [cd_lo, cd_hi]:
    ax.plot([x, x],
            [bracket_y - 0.03, bracket_y + 0.03],
            color='#555555', linewidth=1.0)
ax.text((cd_lo + cd_hi) / 2, bracket_y - 0.06,
        f'CD $= {CD:.3f}$',
        ha='center', va='top',
        fontsize=8, color='#444444',
        fontweight='bold')

# Left side labels
for idx, method in enumerate(left_methods):
    rank  = avg_ranks[methods.index(method)]
    lbl_y = axis_y + 0.9 + idx * 0.65
    col   = colors[method]

    ax.plot(rank, axis_y, 'o',
            color=col, markersize=7, zorder=5,
            markeredgecolor='white', markeredgewidth=1.0)
    ax.plot([rank, rank], [axis_y + 0.08, lbl_y],
            color=col, linewidth=0.9, zorder=3)
    ax.plot([rank, label_x_left], [lbl_y, lbl_y],
            color=col, linewidth=0.9, zorder=3)
    ax.text(label_x_left + 0.03, lbl_y, method,
            ha='right', va='center',
            fontsize=9, color=col)

# Right side labels
for idx, method in enumerate(right_methods):
    rank   = avg_ranks[methods.index(method)]
    lbl_y  = axis_y + 0.9 + idx * 0.65
    col    = colors[method]
    bold   = 'bold' if method == 'Class-Subspace' else 'normal'
    fs     = 9.5   if method == 'Class-Subspace' else 9.0
    marker = '*'   if method == 'Class-Subspace' else 'o'
    ms     = 11    if method == 'Class-Subspace' else 7

    ax.plot(rank, axis_y, marker,
            color=col, markersize=ms, zorder=5,
            markeredgecolor='white', markeredgewidth=1.0)
    ax.plot([rank, rank], [axis_y + 0.08, lbl_y],
            color=col, linewidth=0.9, zorder=3)
    ax.plot([rank, label_x_right], [lbl_y, lbl_y],
            color=col, linewidth=0.9, zorder=3)
    ax.text(label_x_right - 0.03, lbl_y, method,
            ha='left', va='center',
            fontsize=fs, color=col,
            fontweight=bold)

# Title
ax.set_title(
    'Critical Difference Diagram\n'
    r'Friedman test: $\chi^2_F = $' + f'{chi2_F:.3f}' +
    r'$,\ F_F = $' + f'{F_F:.3f}' +
    r'$,\ p = $' + f'{p_value:.3f}' +
    r'$\ \mid\ $Bonferroni-Dunn CD $= $' + f'{CD:.3f}' +
    r'$\ (\alpha=0.05,\ N=8,\ k=4)$',
    fontsize=9, pad=6, loc='center'
)

# Note below
fig.text(0.5, 0.01,
         r'No method differs significantly from Class-Subspace '
         r'(all $|\Delta\bar{r}| \leq$ CD)',
         ha='center', va='bottom',
         fontsize=7.5, color='#444444', style='italic')

# Legend
legend_elements = []
for m in methods:
    marker = '*' if m == 'Class-Subspace' else 'o'
    ms     = 9   if m == 'Class-Subspace' else 7
    label  = m + ' (control)' if m == 'Class-Subspace' else m
    legend_elements.append(
        mlines.Line2D([], [],
                      color=colors[m],
                      marker=marker,
                      markersize=ms,
                      linewidth=0,
                      label=label))

ax.legend(handles=legend_elements,
          loc='lower center',
          bbox_to_anchor=(0.5, -0.04),
          fontsize=8,
          framealpha=1.0,
          edgecolor='#cccccc',
          ncol=4,
          columnspacing=1.0,
          handletextpad=0.4)

plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig('cd_diagram_n8.png', dpi=300, bbox_inches='tight')
plt.savefig('cd_diagram_n8.pdf', bbox_inches='tight')
print("Saved: cd_diagram_n8.png and cd_diagram_n8.pdf")
print("\nDone.")