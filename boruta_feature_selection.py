import os, random, joblib, time, itertools
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, balanced_accuracy_score,
                             matthews_corrcoef, cohen_kappa_score)
from imblearn.metrics import geometric_mean_score
from boruta import BorutaPy
import matplotlib.pyplot as plt
import seaborn as sns
import helpers as hp

sns.set()
plt.rcParams.update({'font.size': 18})
np.random.seed(7)
random.seed(7)

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
BASE_DIR      = 'feature_selections'
DATASET      = 'SMF2016'    # 'SMF2016' or 'Geolife'
CLASSIFIER   = 'XGB'         # 'RF' or 'XGB'
N_ESTIMATORS = 1000
MAX_ITER     = 100          # Boruta max iterations
LABELS       = [0, 1, 2, 3, 4]
LABEL_NAMES  = ['foot', 'bike', 'bus', 'car', 'metro']

# ── DATA PATHS ────────────────────────────────────────────────────────────────
if DATASET == 'SMF2016':
    smf_filepath      = 'data/features-instances.pkl'
else:
    geo_filepath      = 'data/combined-geo.pkl'

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
with open(smf_filepath if DATASET == 'SMF2016' else geo_filepath, 'rb') as f:
    X_train, X_test, Y_train, Y_test = joblib.load(f)

# ── OUTPUT PATH ───────────────────────────────────────────────────────────────
output_dir = os.path.join(BASE_DIR, DATASET, 'boruta-selection', CLASSIFIER)
os.makedirs(output_dir, exist_ok=True)
os.chdir(output_dir)

print(f'Train shape: {X_train.shape}')
print(f'Test shape:  {X_test.shape}')

# ── FEATURE ENGINEERING ───────────────────────────────────────────────────────
X_train = X_train[..., :4]
X_test  = X_test[..., :4]

def fft_transform(data):
    from scipy.fft import fft
    fourier   = fft(data, axis=2)
    magnitude = np.abs(fourier)
    l = magnitude.shape[2] // 2
    return magnitude.take(range(l), axis=2)

def top_n_fft_components(X, n_component=10):
    X_fft       = fft_transform(X)
    top_indices = np.argsort(X_fft, axis=2)[:, :, -n_component:]
    top_fft     = np.take_along_axis(X_fft, top_indices, axis=2)
    top_fft     = np.flip(top_fft, axis=2)
    return top_fft, top_indices

def set_pub_style():
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'STIXGeneral'],
        'mathtext.fontset': 'stix',

        'font.size': 10,
        'axes.titlesize': 11,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,

        'figure.dpi': 300,

        'axes.linewidth': 0.8,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'xtick.minor.size': 2,
        'ytick.minor.size': 2,

        'legend.frameon': False,
    })

def plot_boruta_ranking_pub(
    ranking,
    confirmed_features,
    tentative_features,
    dataset,
    classifier,
    top_n=40,
    save_name="boruta_ranking_plot",
    figsize=(6.5, 3.2)
):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    set_pub_style()

    ranking_plot = ranking.sort_values(ascending=True).head(top_n)

    colors = [
        '#2ca02c' if f in confirmed_features else
        '#ff7f0e' if f in tentative_features else
        '#d62728'
        for f in ranking_plot.index
    ]

    fig, ax = plt.subplots(figsize=figsize)

    ax.bar(
        range(len(ranking_plot)),
        ranking_plot.values,
        color=colors,
        edgecolor='black',
        linewidth=0.4
    )

    ax.set_title(f'Boruta Feature Ranking — {dataset} ({classifier})')
    ax.set_ylabel('Rank (lower = more important)')
    ax.set_xlabel('Feature')

    ax.set_xticks(range(len(ranking_plot)))
    ax.set_xticklabels(ranking_plot.index, rotation=45, ha='right')

    ax.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.6)

    legend_elements = [
        Patch(facecolor='#2ca02c', edgecolor='black', label='Confirmed'),
        Patch(facecolor='#ff7f0e', edgecolor='black', label='Tentative'),
        Patch(facecolor='#d62728', edgecolor='black', label='Rejected'),
    ]
    ax.legend(handles=legend_elements, loc='best')

    plt.tight_layout()

    plt.savefig(f"{save_name}.pdf", bbox_inches='tight')
    plt.savefig(f"{save_name}.png", dpi=300, bbox_inches='tight')

    plt.close()

    print(f"{save_name}.pdf and .png saved.")


def plot_boruta_ranking_pub_v2(
    ranking,
    confirmed_features,
    tentative_features,
    dataset,
    classifier,
    top_n=30,   # ↓ reduce clutter
    save_name="boruta_ranking_plot",
    figsize=(6.5, 5.5)
):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    set_pub_style()

    # Sort (Boruta: lower rank = better)
    ranking_plot = ranking.sort_values(ascending=True).head(top_n)

    # Reverse for barh (best at top)
    ranking_plot = ranking_plot[::-1]

    # Colors
    colors = [
        '#2ca02c' if f in confirmed_features else
        '#ff7f0e' if f in tentative_features else
        '#d62728'
        for f in ranking_plot.index
    ]

    fig, ax = plt.subplots(figsize=figsize)

    ax.barh(
        range(len(ranking_plot)),
        ranking_plot.values,
        color=colors,
        edgecolor='black',
        linewidth=0.4
    )

    ax.set_yticks(range(len(ranking_plot)))
    ax.set_yticklabels(ranking_plot.index)

    ax.set_xlabel('Rank (lower = more important)')
    ax.set_title(f'Boruta Feature Ranking — {dataset} ({classifier})')

    # Subtle grid
    ax.grid(axis='x', linestyle='--', linewidth=0.5, alpha=0.6)

    # Legend
    legend_elements = [
        Patch(facecolor='#2ca02c', edgecolor='black', label='Confirmed'),
        Patch(facecolor='#ff7f0e', edgecolor='black', label='Tentative'),
        Patch(facecolor='#d62728', edgecolor='black', label='Rejected'),
    ]
    ax.legend(handles=legend_elements, loc='lower right')

    plt.tight_layout()

    plt.savefig(f"{save_name}.pdf", bbox_inches='tight')
    plt.savefig(f"{save_name}.png", dpi=300, bbox_inches='tight')

    plt.close()

    print(f"{save_name}.pdf and .png saved.")

def plot_boruta_ranking_pub_v3(
    ranking,
    confirmed_features,
    tentative_features,
    dataset,
    classifier,
    top_n=20,
    save_name="boruta_ranking_plot"
):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    set_pub_style()

    ranking_plot = ranking.sort_values().head(top_n)[::-1]

    colors = [
        '#2ca02c' if f in confirmed_features else
        '#ff7f0e' if f in tentative_features else
        '#d62728'
        for f in ranking_plot.index
    ]

    fig_height = max(4, top_n * 0.28)

    fig, ax = plt.subplots(figsize=(7, fig_height))

    ax.barh(
        ranking_plot.index,
        ranking_plot.values,
        color=colors,
        edgecolor='black',
        linewidth=0.4
    )

    ax.set_xlabel('Boruta Rank (lower = better)')
    ax.set_title(f'Boruta Feature Ranking — {dataset} ({classifier})')

    ax.grid(axis='x', linestyle='--', linewidth=0.5, alpha=0.5)

    legend_elements = [
        Patch(facecolor='#2ca02c', edgecolor='black', label='Confirmed'),
        Patch(facecolor='#ff7f0e', edgecolor='black', label='Tentative'),
        Patch(facecolor='#d62728', edgecolor='black', label='Rejected'),
    ]

    ax.legend(
        handles=legend_elements,
        bbox_to_anchor=(1.02, 1),
        loc='upper left'
    )

    plt.tight_layout()

    plt.savefig(f"{save_name}.pdf", bbox_inches='tight')
    plt.savefig(f"{save_name}.png", dpi=300, bbox_inches='tight')

    plt.close()

set_pub_style()

x_train_fft, train_idx = top_n_fft_components(X_train, 10)
x_test_fft,  test_idx  = top_n_fft_components(X_test,  10)

train_idx = np.asarray([i + 1 for i in train_idx])
test_idx  = np.asarray([i + 1 for i in test_idx])

X_train = hp.feature_statistics(X_train)
X_test  = hp.feature_statistics(X_test)

n_components = x_train_fft.shape[2]

X_train = np.swapaxes(X_train, 3, 2).reshape(X_train.shape[0], -1)
X_test  = np.swapaxes(X_test,  3, 2).reshape(X_test.shape[0],  -1)

attr = ['speed', 'accel', 'jerk', 'b-rate']
stat = ['min', 'max', 'mean', 'std', 'median',
        'mad', 'iqr', 'p25', 'p75', 'p85']
time_domain_feat_stat = ["_".join(i)
                          for i in itertools.product(attr, stat)]

X_train = pd.DataFrame(X_train, columns=time_domain_feat_stat)
X_test  = pd.DataFrame(X_test,  columns=time_domain_feat_stat)

freq_features = ['speed_fft', 'accel_fft', 'jerk_fft', 'b-rate_fft']
top_n         = [f'top_{n+1}' for n in range(n_components)]
freq_features = ["_".join(i) for i in itertools.product(freq_features, top_n)]

x_train_fft = np.swapaxes(train_idx, 3, 2).reshape(train_idx.shape[0], -1)
x_test_fft  = np.swapaxes(test_idx,  3, 2).reshape(test_idx.shape[0],  -1)

x_train_fft = pd.DataFrame(x_train_fft, columns=freq_features)
x_test_fft  = pd.DataFrame(x_test_fft,  columns=freq_features)

X_train = pd.concat([X_train, x_train_fft], axis=1)
X_test  = pd.concat([X_test,  x_test_fft],  axis=1)

print(f'Full feature matrix shape: {X_train.shape}')

# ── BORUTA FEATURE SELECTION ──────────────────────────────────────────────────
print('\nRunning Boruta feature selection...')
print('Note: This may take 30-60 minutes depending on dataset size.')

# Boruta requires a RF estimator internally
rf_for_boruta = RandomForestClassifier(
    n_estimators=500,       # smaller for speed inside Boruta
    n_jobs=-1,
    random_state=7,
    max_depth=5             # limit depth for speed
)

boruta_selector = BorutaPy(
    estimator=rf_for_boruta,
    n_estimators=100, # 'auto',
    max_iter=MAX_ITER,
    random_state=7,
    verbose=2               # prints progress per iteration
)

start_boruta = time.time()
boruta_selector.fit(X_train.values, Y_train.values
                    if hasattr(Y_train, 'values') else Y_train)
end_boruta = time.time()
print(f'Boruta completed in {(end_boruta - start_boruta)/60:.1f} minutes')

# Get selected features
selected_mask    = boruta_selector.support_
tentative_mask   = boruta_selector.support_weak_
feature_names    = X_train.columns

confirmed_features = list(feature_names[selected_mask])
tentative_features = list(feature_names[tentative_mask])
rejected_features  = list(feature_names[~selected_mask & ~tentative_mask])

print(f'\nConfirmed features:  {len(confirmed_features)}')
print(f'Tentative features:  {len(tentative_features)}')
print(f'Rejected features:   {len(rejected_features)}')

# Use confirmed features only for training
boruta_features = confirmed_features
print(f'\nUsing {len(boruta_features)} confirmed features for training.')

# Save selected features to txt
with open('boruta_selected_features.txt', 'w') as f:
    f.write(f'Boruta Feature Selection Results\n')
    f.write(f'Dataset:    {DATASET}\n')
    f.write(f'Classifier: {CLASSIFIER}\n')
    f.write(f'Max iterations: {MAX_ITER}\n')
    f.write(f'Duration: {(end_boruta - start_boruta)/60:.1f} minutes\n\n')
    f.write(f'Confirmed features ({len(confirmed_features)}):\n')
    for feat in confirmed_features:
        f.write(f'  {feat}\n')
    f.write(f'\nTentative features ({len(tentative_features)}):\n')
    for feat in tentative_features:
        f.write(f'  {feat}\n')
    f.write(f'\nRejected features ({len(rejected_features)}):\n')
    for feat in rejected_features:
        f.write(f'  {feat}\n')
print('boruta_selected_features.txt saved.')

# Save feature ranking
ranking = pd.Series(boruta_selector.ranking_,
                     index=feature_names).sort_values()
ranking.to_csv('boruta_feature_ranking.csv', header=['Rank'])
print('boruta_feature_ranking.csv saved.')

# Apply selection
X_train_sel = X_train[boruta_features]
X_test_sel  = X_test[boruta_features]
print(f'Selected feature matrix shape: {X_train_sel.shape}')

# ── TRAIN CLASSIFIER ──────────────────────────────────────────────────────────
print(f'\nTraining {CLASSIFIER}...')
start_time = time.time()

if CLASSIFIER == 'RF':
    model = RandomForestClassifier(n_estimators=N_ESTIMATORS,
                                   n_jobs=-1, random_state=7)
else:
    model = XGBClassifier(n_estimators=N_ESTIMATORS,
                          random_state=7, n_jobs=-1)

model.fit(X_train_sel, Y_train)
end_time = time.time()
print(f'Training done in {(end_time - start_time):.1f}s')

# ── EVALUATE ──────────────────────────────────────────────────────────────────
y_pred    = model.predict(X_test_sel)
pred_prob = model.predict_proba(X_test_sel)

predictions = pd.DataFrame({'true_label': Y_test,
                             'prediction': y_pred}).astype(int)
predictions.to_csv('predictions.csv', index=False)
np.save('predict-proba.npy', pred_prob)
print('predictions.csv and predict-proba.npy saved.')

# ── METRICS ───────────────────────────────────────────────────────────────────
test_acc  = accuracy_score(Y_test, y_pred)
recall    = recall_score(Y_test, y_pred, average='weighted')
precision = precision_score(Y_test, y_pred, average='weighted')
f1        = f1_score(Y_test, y_pred, average='weighted')
roc       = roc_auc_score(Y_test, pred_prob, average='weighted',
                           multi_class='ovr', labels=LABELS)
bal_acc   = balanced_accuracy_score(Y_test, y_pred)
gmean     = geometric_mean_score(Y_test, y_pred, average='weighted',
                                  correction=0.001)
matthews  = matthews_corrcoef(Y_test, y_pred)
kappa     = cohen_kappa_score(Y_test, y_pred)

print(f'\nAccuracy:  {test_acc:.4f}')
print(f'ROC-AUC:   {roc:.4f}')
print(f'F1:        {f1:.4f}')

report = classification_report(Y_test, y_pred, labels=LABELS)
print(report)

# ── SAVE REPORT ───────────────────────────────────────────────────────────────
with open('report.txt', 'w') as f:
    f.write(f'Dataset:    {DATASET}\n')
    f.write(f'Classifier: {CLASSIFIER}\n')
    f.write(f'Method:     Boruta\n')
    f.write(f'N features selected: {len(boruta_features)} / {X_train.shape[1]}\n\n')
    f.write(f'Test accuracy:\t\t {test_acc}\n')
    f.write(f'Recall:\t\t {recall}\n')
    f.write(f'Precision:\t {precision}\n')
    f.write(f'f1_score:\t {f1}\n')
    f.write(f'ROC AUC score:\t {roc}\n')
    f.write(f'Balanced accuracy: {bal_acc}\n')
    f.write(f'G-Mean: {gmean}\n')
    f.write(f'matthews_coef: {matthews}\n')
    f.write(f'Cohen Kappa: {kappa}\n')
    f.write('\nConfusion Matrix:\n')
    f.write(str(confusion_matrix(Y_test, y_pred, labels=LABELS)))
    f.write('\n\nClassification Report:\n')
    f.write(report)

print('report.txt saved.')

# ── PLOTS ─────────────────────────────────────────────────────────────────────
ConfusionM = confusion_matrix(Y_test, y_pred, labels=LABELS)

hp.plot_confusion_matrix(ConfusionM,
                          classes=np.asarray(LABEL_NAMES),
                          normalize=True,
                          file='confusion_matrix_normalized',
                          title='Normalized Confusion Matrix')

hp.plot_confusion_matrix(ConfusionM,
                          classes=np.asarray(LABEL_NAMES),
                          normalize=False,
                          file='confusion_matrix',
                          title='Confusion Matrix')

hp.plot_confusion_matrix_no_color(ConfusionM,
                                   classes=np.asarray(LABEL_NAMES),
                                   normalize=False,
                                   file='confusion_matrix_no_color',
                                   title='Confusion Matrix')

hp.plot_classification_report(report,
                               file=CLASSIFIER,
                               title='Classification Report')

# Boruta ranking plot
#plt.figure(figsize=(14, 6))
#ranking.head(40).plot(kind='bar',
#                       color=['green' if f in confirmed_features
#                              else 'orange' if f in tentative_features
#                              else 'red'
#                              for f in ranking.head(40).index])
#plt.title(f'Boruta Feature Ranking — {DATASET} ({CLASSIFIER})')
#plt.ylabel('Rank (lower = more important)')
#plt.xlabel('Feature')
#plt.tight_layout()
#plt.savefig('boruta_ranking_plot.png', dpi=150)
#plt.close()
#print('boruta_ranking_plot.png saved.')

plot_boruta_ranking_pub_v3(
    ranking=ranking,
    confirmed_features=confirmed_features,
    tentative_features=tentative_features,
    dataset=DATASET,
    classifier=CLASSIFIER,
    top_n=40,
    save_name='boruta_ranking_plot'
)

print(f'\nAll done. Results saved to: {output_dir}')