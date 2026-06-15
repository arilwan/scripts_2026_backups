import os, random, joblib, time, itertools
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, balanced_accuracy_score,
                             matthews_corrcoef, cohen_kappa_score)
from imblearn.metrics import geometric_mean_score
import matplotlib.pyplot as plt
import seaborn as sns
import helpers as hp

sns.set()
plt.rcParams.update({'font.size': 18})
np.random.seed(7)
random.seed(7)

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
BASE_DIR      = 'feature_selections'
DATASET       = 'SMF2016'          # 'SMF2016' or 'Geolife'
CLASSIFIER    = 'XGB'               # 'RF' or 'XGB'
MI_THRESHOLD  = 0.2               # features with MI score >= threshold are kept
TOP_K         = 50
N_ESTIMATORS  = 1000              # 5000 or 1000
LABELS        = [0, 1, 2, 3, 4]
LABEL_NAMES   = ['foot', 'bike', 'bus', 'car', 'metro']

# ── DATA PATHS ────────────────────────────────────────────────────────────────
if DATASET == 'SMF2016':
    smf_filepath      = 'data/features-instances.pkl'
else:
    geo_filepath      = 'data/combined-geo.pkl'

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
with open(smf_filepath if DATASET == 'SMF2016' else geo_filepath, 'rb') as f:
    X_train, X_test, Y_train, Y_test = joblib.load(f)

# ── OUTPUT PATH ───────────────────────────────────────────────────────────────
output_dir = os.path.join(BASE_DIR, DATASET, 'mi-selection', CLASSIFIER)
os.makedirs(output_dir, exist_ok=True)
os.chdir(output_dir)

print(f'Train shape: {X_train.shape}')
print(f'Test shape:  {X_test.shape}')

# ── FEATURE ENGINEERING ───────────────────────────────────────────────────────
# Keep only first 4 sensor channels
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

def plot_mi_distribution_pub(mi_series, threshold=None,
                             bins=50,
                             figsize=(6, 4),
                             filename='mi_distribution_hist.pdf'):

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)

    ax.hist(mi_series.values, bins=bins,
            edgecolor='black', linewidth=0.5)

    ax.set_title('Distribution of Mutual Information Scores', pad=6)
    ax.set_xlabel('MI Score')
    ax.set_ylabel('Number of Features')

    if threshold is not None:
        ax.axvline(threshold, linestyle='--', color='red', linewidth=1,
                   label=f'Threshold = {threshold:.2f}')
        ax.legend()

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight')
    plt.close()

    print(f'{filename} saved.')

def plot_mi_bar_pub_full(mi_series,
                        threshold=None,
                        figsize=(10, 5),
                        filename='mi_scores_plot.pdf'):
    """
    Publication-quality MI bar plot using ALL features (no Top-K).
    Includes threshold marker.
    """

    import matplotlib.pyplot as plt

    # Ensure sorted (important for interpretation)
    mi_series = mi_series.sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=figsize)

    ax.bar(range(len(mi_series)),
           mi_series.values,
           edgecolor='black',
           linewidth=0.4)

    # Titles and labels
    ax.set_title('Mutual Information Scores', pad=6)
    ax.set_ylabel('MI Score')
    ax.set_xlabel('Feature')

    # Threshold line
    if threshold is not None:
        ax.axhline(threshold,
                   linestyle='--',
                   linewidth=1, color='red',
                   label=f'Threshold = {threshold:.2f}')
        ax.legend()

    # X ticks (rotate for readability)
    ax.set_xticks(range(len(mi_series)))
    ax.set_xticklabels(mi_series.index, rotation=90)

    # Clean journal style
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()

    # Save as vector (preferred)
    plt.savefig(filename, bbox_inches='tight')
    plt.close()

    print(f'{filename} saved (publication quality).')

set_pub_style()

x_train_fft, train_idx = top_n_fft_components(X_train, 10)
x_test_fft,  test_idx  = top_n_fft_components(X_test,  10)

# index from 1
train_idx = np.asarray([i + 1 for i in train_idx])
test_idx  = np.asarray([i + 1 for i in test_idx])

# time-domain statistics
X_train = hp.feature_statistics(X_train)
X_test  = hp.feature_statistics(X_test)

n_components = x_train_fft.shape[2]

X_train = np.swapaxes(X_train, 3, 2).reshape(X_train.shape[0], -1)
X_test  = np.swapaxes(X_test,  3, 2).reshape(X_test.shape[0],  -1)

attr = ['speed', 'accel', 'jerk', 'b-rate']
stat = ['min', 'max', 'mean', 'std', 'median', 'mad', 'iqr', 'p25', 'p75', 'p85']
time_domain_feat_stat = ["_".join(i) for i in itertools.product(attr, stat)]

X_train = pd.DataFrame(X_train, columns=time_domain_feat_stat)
X_test  = pd.DataFrame(X_test,  columns=time_domain_feat_stat)

freq_features = ['speed_fft', 'accel_fft', 'jerk_fft', 'b-rate_fft']
top_n         = [f'top_{n+1}' for n in range(n_components)]
freq_features = ["_".join(i) for i in itertools.product(freq_features, top_n)]

# NOTE: indices used here NOT FFT values — consistent with your original code
x_train_fft = np.swapaxes(train_idx, 3, 2).reshape(train_idx.shape[0], -1)
x_test_fft  = np.swapaxes(test_idx,  3, 2).reshape(test_idx.shape[0],  -1)

x_train_fft = pd.DataFrame(x_train_fft, columns=freq_features)
x_test_fft  = pd.DataFrame(x_test_fft,  columns=freq_features)

X_train = pd.concat([X_train, x_train_fft], axis=1)
X_test  = pd.concat([X_test,  x_test_fft],  axis=1)

print(f'Full feature matrix shape: {X_train.shape}')

# ── MUTUAL INFORMATION FEATURE SELECTION ──────────────────────────────────────
print('\nComputing Mutual Information scores...')
mi_scores = mutual_info_classif(X_train, Y_train,
                                 random_state=7, ) # n_jobs=-1)

mi_series = pd.Series(mi_scores, index=X_train.columns)
mi_series = mi_series.sort_values(ascending=False)

#plot_mi_distribution(mi_series)
plot_mi_distribution_pub(mi_series)

# Save full MI scores
mi_series.to_csv('mi_scores.csv', header=['MI_score'])
print(f'MI scores saved to mi_scores.csv')

# Select features above threshold
mi_features = list(mi_series[mi_series >= MI_THRESHOLD].index)
#mi_features = list(mi_series.head(TOP_K).index)
print(f'Features selected (MI >= {MI_THRESHOLD}): {len(mi_features)} / {X_train.shape[1]}')

# Save selected features to txt
with open('mi_selected_features.txt', 'w') as f:
    f.write(f'MI Threshold: {MI_THRESHOLD}\n')
    f.write(f'Number of selected features: {len(mi_features)}\n')
    f.write(f'Dataset: {DATASET}\n')
    f.write(f'Classifier: {CLASSIFIER}\n\n')
    f.write('Selected features:\n')
    for feat in mi_features:
        f.write(f'  {feat}  (MI={mi_series[feat]:.6f})\n')
print('Selected features saved to mi_selected_features.txt')

# Apply selection
X_train_sel = X_train[mi_features]
X_test_sel  = X_test[mi_features]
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

# Save predictions and probabilities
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
    f.write(f'Method:     Mutual Information (threshold={MI_THRESHOLD})\n')
    f.write(f'N features selected: {len(mi_features)} / {X_train.shape[1]}\n\n')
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

# MI score bar plot
plot_mi_bar_pub_full(mi_series, threshold=MI_THRESHOLD)

print(f'\nAll done. Results saved to: {output_dir}')