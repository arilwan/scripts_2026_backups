import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

MM = 1 / 25.4

import matplotlib as mpl
mpl.rcParams.update({
    'font.family':      'sans-serif',
    'font.sans-serif':  ['Liberation Sans', 'DejaVu Sans'],
    'font.size':        7,
    'pdf.fonttype':     42,
    'ps.fonttype':      42,
    'figure.dpi':       300,
    'savefig.dpi':      300,
    'savefig.bbox':     'tight',
})

# ── Canvas: Springer double-column 174 mm, taller for clarity ────────────────
fig_w = 174 * MM
fig_h = 100 * MM
fig, ax = plt.subplots(figsize=(fig_w, fig_h))
ax.set_xlim(0, 174)
ax.set_ylim(0, 100)
ax.axis('off')
fig.patch.set_facecolor('white')

C_PANEL  = '#eef2f7'
C_BORDER = '#1a1a2e'
C_BOX    = '#ffffff'
C_BOXBD  = '#1a1a2e'
C_ICONBG = '#dce8f4'
C_BLUE   = '#3a7abf'
C_TEXT   = '#1a1a2e'
C_GRAY   = '#505050'

lw_panel = 0.8
lw_box   = 0.55
lw_thin  = 0.45

def rrect(ax, x, y, w, h, fc, ec, lw, r=1.2, zorder=2):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0,rounding_size={r}",
                       linewidth=lw, edgecolor=ec, facecolor=fc,
                       zorder=zorder, clip_on=False)
    ax.add_patch(p)

def txt(ax, x, y, s, fs=6.5, bold=False, color=C_TEXT, ha='center', va='center', zorder=6):
    ax.text(x, y, s, fontsize=fs, fontweight='bold' if bold else 'normal',
            color=color, ha=ha, va=va, zorder=zorder,
            transform=ax.transData, clip_on=False)

def arr(ax, x0, y0, x1, y1, color=C_BORDER, lw=0.55, ms=5):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, mutation_scale=ms),
                zorder=7, clip_on=False)

def fat_arr(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='->', color=C_BLUE,
                                lw=1.5, mutation_scale=9),
                zorder=8, clip_on=False)

def elbow_arr(ax, x0, y0, x1, y1, color=C_BORDER, lw=0.55, ms=5):
    """Right-angle arrow: go right then up/down."""
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, mutation_scale=ms,
                                connectionstyle='angle,angleA=0,angleB=90,rad=1'),
                zorder=7, clip_on=False)

# ════════════════════════════════════════════════════════════════════════════
#  PANEL 1 – Data Preprocessing   x: 1…68
# ════════════════════════════════════════════════════════════════════════════
P1x, P1y, P1w, P1h = 1, 2, 67, 96
rrect(ax, P1x, P1y, P1w, P1h, C_PANEL, C_BORDER, lw_panel, r=2.5, zorder=1)
txt(ax, P1x+P1w/2, P1y+P1h-4.5, 'Data Preprocessing', fs=7.5, bold=True)

# ── DB icon: left side, vertically centred ───────────────────────────────────
def db_icon(cx, cy, w=7, h=9):
    ew, eh = w, w*0.30
    rect = FancyBboxPatch((cx-w/2, cy-h/2+eh/2), w, h-eh,
                          boxstyle="square,pad=0", linewidth=0.5,
                          edgecolor=C_BOXBD, facecolor='#c4d5e8', zorder=3, clip_on=False)
    ax.add_patch(rect)
    for yy, fc in [(cy-h/2+eh/2, '#a8bdd4'), (cy+h/2-eh/2, '#dce8f6')]:
        e = mpatches.Ellipse((cx, yy), ew, eh, linewidth=0.5,
                              edgecolor=C_BOXBD, facecolor=fc, zorder=4, clip_on=False)
        ax.add_patch(e)

db_cx, db_cy = P1x+6.5, 52
db_icon(db_cx, db_cy)
txt(ax, db_cx, db_cy-7.5,  'Input Data',         fs=6.0, bold=True)
txt(ax, db_cx, db_cy-10.5, '(GPS trajectories)', fs=5.2, color=C_GRAY)

# arrow DB → Trip box
arr(ax, db_cx+3.5, db_cy, db_cx+11, db_cy)

# ── Trip preprocessing box  (col 2, top) ─────────────────────────────────────
Bx, By, Bw, Bh = P1x+18, 68, 30, 23
rrect(ax, Bx, By, Bw, Bh, C_BOX, C_BOXBD, lw_box, r=1.5)
txt(ax, Bx+Bw/2, By+Bh-5,   'Trip preprocessing',  fs=6.5, bold=True)
for i, line in enumerate(['● Trip chaining',
                           '● Trip segmentation',
                           '   & segments filtering']):
    txt(ax, Bx+3, By+Bh-11-i*3.8, line, fs=5.6, color=C_GRAY, ha='left')

# ── Instances Creation box (col 2, below) ────────────────────────────────────
Cx, Cy, Cw, Ch = P1x+18, 38, 30, 23
rrect(ax, Cx, Cy, Cw, Ch, C_BOX, C_BOXBD, lw_box, r=1.5)
txt(ax, Cx+Cw/2, Cy+Ch-5,   'Instances Creation',  fs=6.5, bold=True)
for i, line in enumerate(['● Point-level motion',
                           '   characteristics',
                           '● Feature engineering']):
    txt(ax, Cx+3, Cy+Ch-11-i*3.8, line, fs=5.6, color=C_GRAY, ha='left')

# arrow Trip → Instances
arr(ax, Bx+Bw/2, By, Bx+Bw/2, Cy+Ch)

# ── Processed Instances box (col 3, right, vertically centred) ───────────────
PIx, PIy, PIw, PIh = P1x+P1w-18, 47, 16, 14
rrect(ax, PIx, PIy, PIw, PIh, C_BOX, C_BOXBD, lw_box, r=1.5)
txt(ax, PIx+PIw/2, PIy+PIh/2+2.5, 'Processed', fs=6.2)
txt(ax, PIx+PIw/2, PIy+PIh/2-2.5, 'Instances', fs=6.2)

# elbow arrows from Trip and Instances → Processed Instances
elbow_arr(ax, Bx+Bw, By+Bh/2, PIx+PIw/2, PIy+PIh)
arr(ax, Cx+Cw, Cy+Ch/2, PIx, Cy+Ch/2)

# ── Feature boxes (bottom) ────────────────────────────────────────────────────
Fy, Fw, Fh = 10, 25, 15
Fx1 = P1x + 8
Fx2 = Fx1 + Fw + 5

for Fxi, lbl1, lbl2, icon in [
    (Fx1, 'Time Domain',  'Features',        'clock'),
    (Fx2, 'Freq. Domain', 'Features (FFT)',  'wave')
]:
    rrect(ax, Fxi, Fy, Fw, Fh, C_ICONBG, C_BOXBD, lw_box, r=1.2)
    icx = Fxi + 4.5
    icy = Fy + Fh/2
    if icon == 'clock':
        c = plt.Circle((icx, icy), 3.0, fill=False,
                        edgecolor=C_BORDER, linewidth=0.55, zorder=5, clip_on=False)
        ax.add_patch(c)
        ax.plot([icx, icx],       [icy, icy+2.1], color=C_BORDER, lw=0.55, zorder=6, clip_on=False)
        ax.plot([icx, icx+1.5],   [icy, icy],     color=C_BORDER, lw=0.55, zorder=6, clip_on=False)
    else:
        xw = np.linspace(icx-3, icx+3, 40)
        yw = icy + 1.5*np.sin(np.linspace(0, 3*np.pi, 40))
        ax.plot(xw, yw, color=C_BORDER, lw=0.65, zorder=6, clip_on=False)
    txt(ax, Fxi+Fw/2+1, Fy+Fh/2+2.8, lbl1, fs=5.6)
    txt(ax, Fxi+Fw/2+1, Fy+Fh/2-1.5, lbl2, fs=5.6)

# arrows Instances → feature boxes
arr(ax, Cx+Cw/2-5, Cy, Fx1+Fw/2, Fy+Fh)
arr(ax, Cx+Cw/2+5, Cy, Fx2+Fw/2, Fy+Fh)

# ════════════════════════════════════════════════════════════════════════════
#  PANEL 2 – Class-Subspace Feature Selection   x: 71…121
# ════════════════════════════════════════════════════════════════════════════
P2x, P2y, P2w, P2h = 70, 2, 50, 96
rrect(ax, P2x, P2y, P2w, P2h, C_PANEL, C_BORDER, lw_panel, r=2.5, zorder=1)
txt(ax, P2x+P2w/2, P2y+P2h-4,   'Class-Subspace Feature', fs=7.5, bold=True)
txt(ax, P2x+P2w/2, P2y+P2h-8.5, 'Selection',               fs=7.5, bold=True)

Tx, Ty, Tw, Th = P2x+5, 73, 40, 10
rrect(ax, Tx, Ty, Tw, Th, C_BOX, C_BOXBD, lw_box, r=1.5)
txt(ax, Tx+Tw/2, Ty+Th/2, 'Train an initial Classifier', fs=6.3)

arr(ax, Tx+Tw/2, Ty, Tx+Tw/2, Ty-5)

Sx, Sy, Sw, Sh = P2x+5, 57, 40, 10
rrect(ax, Sx, Sy, Sw, Sh, C_BOX, C_BOXBD, lw_box, r=1.5)
txt(ax, Sx+Sw/2, Sy+Sh/2, 'Compute SHAP values', fs=6.3)

arr(ax, Sx+Sw/2, Sy, Sx+Sw/2, Sy-5)

txt(ax, P2x+P2w/2, Sy-8, 'Subspace Selection', fs=6.5)

# Stacked subspace boxes
sb_x0, sb_y0, sb_w, sb_h = P2x+6, 36, 36, 8
for k, label in enumerate(['Class 1 Subspace', 'Class 2 Subspace']):
    rrect(ax, sb_x0+k*2, sb_y0-k*2.8, sb_w-k*2, sb_h,
          C_BOX, C_BOXBD, lw_thin, r=1.0, zorder=2+k)
    txt(ax, sb_x0+k*2+(sb_w-k*2)/2, sb_y0-k*2.8+sb_h/2, label, fs=6.0, zorder=5+k)

txt(ax, P2x+P2w/2, sb_y0-11, '.  .  .', fs=7, color=C_GRAY)

rrect(ax, sb_x0+5, sb_y0-16, sb_w-5, sb_h, C_BOX, C_BOXBD, lw_thin, r=1.0, zorder=4)
txt(ax, sb_x0+5+(sb_w-5)/2, sb_y0-16+sb_h/2, 'Class N Subspace', fs=6.0, zorder=6)

# fat arrow P1 → P2
fat_arr(ax, P1x+P1w, PIy+PIh/2, P2x, PIy+PIh/2)

# ════════════════════════════════════════════════════════════════════════════
#  PANEL 3 – Model Training & Evaluation   x: 123…173
# ════════════════════════════════════════════════════════════════════════════
P3x, P3y, P3w, P3h = 122, 2, 51, 96
rrect(ax, P3x, P3y, P3w, P3h, C_PANEL, C_BORDER, lw_panel, r=2.5, zorder=1)
txt(ax, P3x+P3w/2, P3y+P3h-4.5, 'Model Training & Evaluation', fs=7.5, bold=True)

# Class-Specific Model – outer label
txt(ax, P3x+P3w/2, P3y+P3h-11, 'Class-Specific Model', fs=6.3)

# Stacked model boxes
cm_x0, cm_y0, cm_w, cm_h = P3x+7, 73, 36, 8
for k, label in enumerate(['Class 1 Model', 'Class 2 Model']):
    rrect(ax, cm_x0+k*2, cm_y0-k*3, cm_w-k*2, cm_h,
          C_BOX, C_BOXBD, lw_thin, r=1.0, zorder=2+k)
    txt(ax, cm_x0+k*2+(cm_w-k*2)/2, cm_y0-k*3+cm_h/2, label, fs=6.0, zorder=5+k)

txt(ax, P3x+P3w/2, cm_y0-11, '.  .  .', fs=7, color=C_GRAY)

rrect(ax, cm_x0+5, cm_y0-16, cm_w-5, cm_h, C_BOX, C_BOXBD, lw_thin, r=1.0, zorder=4)
txt(ax, cm_x0+5+(cm_w-5)/2, cm_y0-16+cm_h/2, 'Class N Model', fs=6.0, zorder=6)

# outer box around stacked
rrect(ax, cm_x0-2, cm_y0-19, cm_w+6, cm_h+21,
      'none', C_BOXBD, lw_box*0.9, r=2.0, zorder=2)

# arrow: stacked → Mode Prediction
arr(ax, P3x+P3w/2, cm_y0-19, P3x+P3w/2, cm_y0-25)

# Mode Prediction box
MP_x, MP_y, MP_w, MP_h = P3x+4, 28, 43, 13
rrect(ax, MP_x, MP_y, MP_w, MP_h, C_BOX, C_BOXBD, lw_box, r=1.5)
txt(ax, MP_x+MP_w/2, MP_y+MP_h-4, 'Mode Prediction', fs=6.5)
AP_x, AP_y, AP_w, AP_h = MP_x+4, MP_y+1.5, 35, 7
rrect(ax, AP_x, AP_y, AP_w, AP_h, C_ICONBG, C_BOXBD, lw_thin, r=1.0, zorder=4)
txt(ax, AP_x+AP_w/2, AP_y+AP_h/2, 'Aggregate Predictions', fs=5.8, zorder=5)

# arrow: Mode Prediction → Transportation Mode
arr(ax, MP_x+MP_w/2, MP_y, MP_x+MP_w/2, MP_y-6)

# Transportation Mode
TM_x, TM_y, TM_w, TM_h = P3x+4, 9, 43, 11
rrect(ax, TM_x, TM_y, TM_w, TM_h, C_BOX, C_BOXBD, lw_box, r=1.5)
txt(ax, TM_x+TM_w/2, TM_y+TM_h/2, 'Transportation Mode', fs=6.5, bold=True)

# fat arrow P2 → P3
fat_arr(ax, P2x+P2w, PIy+PIh/2, P3x, PIy+PIh/2)

# ── Save ─────────────────────────────────────────────────────────────────────
plt.savefig('SMF2016/fig1_springer.pdf', format='pdf')
plt.savefig('SMF2016/fig1_springer.png', format='png', dpi=300)
plt.savefig('SMF2016/fig1_check2.png', format='png', dpi=200)
print("Done.")