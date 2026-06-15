import os

os.chdir('statistical-test')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib as mpl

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
methods      = ['SFFS', 'MI', 'Boruta', 'Class-Subspace']
avg_ranks    = [2.75,   2.75,  2.25,    2.25]
CD           = 2.1854
F_F          = 0.158
chi2_F       = 0.600
p_value      = 0.922
control      = 'Class-Subspace'
control_rank = 2.25

colors = {
    'SFFS':           '#2166AC',
    'MI':             '#4DAC26',
    'Boruta':         '#E08214',
    'Class-Subspace': '#D6604D',
}

# ── FIGURE ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.set_xlim(4.6, 0.4)
ax.set_ylim(-0.3, 3.2)
ax.axis('off')

axis_y = 0.5

# ── AXIS LINE ─────────────────────────────────────────────────────────────────
ax.plot([4.5, 0.5], [axis_y, axis_y],
        color='black', linewidth=1.8, zorder=1)

for r in [1, 1.5, 2, 2.5, 3, 3.5, 4]:
    h = 0.04 if r % 1 != 0 else 0.08
    ax.plot([r, r], [axis_y - h, axis_y + h],
            color='black', linewidth=1.2, zorder=2)
for r in [1, 2, 3, 4]:
    ax.text(r, axis_y - 0.13, str(r),
            ha='center', va='top', fontsize=9)

ax.text(2.5, axis_y - 0.30,
        'Average Rank',
        ha='center', va='top', fontsize=9)

# ── CD BRACKET (below axis, clear of labels) ──────────────────────────────────
cd_lo     = control_rank - CD / 2   # 1.157
cd_hi     = control_rank + CD / 2   # 3.343
bracket_y = axis_y - 0.48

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
        r'CD $= 2.185$',
        ha='center', va='top',
        fontsize=8, color='#444444',
        fontweight='bold')

# ── DOTS ON AXIS ──────────────────────────────────────────────────────────────
# Horizontal offset for tied methods so all dots visible on axis
x_offsets = {
    'SFFS':           +0.07,
    'MI':             -0.07,
    'Boruta':         +0.07,
    'Class-Subspace': -0.07,
}

for method in methods:
    rank  = avg_ranks[methods.index(method)]
    x_dot = rank + x_offsets[method]
    col   = colors[method]
    marker = '*' if method == control else 'o'
    ms     = 12  if method == control else 8

    ax.plot(x_dot, axis_y, marker,
            color=col, markersize=ms, zorder=6,
            markeredgecolor='white', markeredgewidth=1.0)

# ── LABELS AND CONNECTORS ─────────────────────────────────────────────────────
label_configs = {
    'SFFS':           {'rank': 2.75, 'row': 2},
    'MI':             {'rank': 2.75, 'row': 1},
    'Boruta':         {'rank': 2.25, 'row': 1},
    'Class-Subspace': {'rank': 2.25, 'row': 2},
}

row_y = {1: axis_y + 1.00, 2: axis_y + 1.85}

for method, cfg in label_configs.items():
    rank  = cfg['rank']
    lbl_y = row_y[cfg['row']]
    x_dot = rank + x_offsets[method]
    col   = colors[method]
    bold  = 'bold' if method == control else 'normal'
    fs    = 9.5   if method == control else 9.0
    lw    = 1.6   if method == control else 1.0

    # Connector from dot to label
    ax.plot([x_dot, x_dot],
            [axis_y + 0.10, lbl_y - 0.14],
            color=col, linewidth=0.9,
            linestyle=':', alpha=0.8, zorder=3)

    # Label box
    ax.text(x_dot, lbl_y, method,
            ha='center', va='center',
            fontsize=fs, color=col,
            fontweight=bold,
            bbox=dict(
                boxstyle='round,pad=0.25',
                facecolor='white',
                edgecolor=col,
                linewidth=lw,
                alpha=1.0))

# ── TITLE ─────────────────────────────────────────────────────────────────────
ax.set_title(
    'Critical Difference Diagram\n'
    r'Friedman test: $\chi^2_F = 0.600$, $F_F = 0.158$, '
    r'$p = 0.922$ $\mid$ Bonferroni-Dunn '
    r'CD $= 2.185$ ($\alpha = 0.05$, $N = 4$, $k = 4$)',
    fontsize=9, pad=6, loc='center'
)

# ── LEGEND (top right, inside plot, no overlap) ───────────────────────────────
legend_elements = []
for m in methods:
    marker = '*' if m == control else 'o'
    ms     = 9   if m == control else 7
    label  = m + ' (control)' if m == control else m
    legend_elements.append(
        mlines.Line2D([], [],
                      color=colors[m],
                      marker=marker,
                      markersize=ms,
                      linewidth=0,
                      label=label))

ax.legend(handles=legend_elements,
          loc='upper left',
          bbox_to_anchor=(0.0, 0.98),
          fontsize=8,
          framealpha=1.0,
          edgecolor='#cccccc',
          ncol=1,
          handletextpad=0.4,
          borderpad=0.5)

# ── NOTE (bottom centre, clear of legend) ─────────────────────────────────────
fig.text(0.5, 0.01,
         r'No method differs significantly from Class-Subspace '
         r'(all $|\Delta\bar{r}| \leq 0.5 \ll \mathrm{CD} = 2.185$)',
         ha='center', va='bottom',
         fontsize=7.5, color='#444444', style='italic')

plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig('cd_diagram_final2.png', dpi=300, bbox_inches='tight')
plt.savefig('cd_diagram_final2.pdf', bbox_inches='tight')
print("Saved: cd_diagram_final2.png and cd_diagram_final2.pdf")