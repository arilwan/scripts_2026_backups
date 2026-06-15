import os, time, gc, random, joblib, itertools
import numpy as np
import pandas as pd
from scipy.fft import fft
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, balanced_accuracy_score,
                             matthews_corrcoef, cohen_kappa_score)
from imblearn.metrics import geometric_mean_score
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import helpers as hp
import psutil

sns.set()
plt.rcParams.update({'font.size': 18})
np.random.seed(7)
random.seed(7)

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
DATASET      = 'SMF2016'    # 'SMF2016' or 'Geolife'
CLASSIFIER   = 'RF'         # 'RF' or 'XGB'
RHO          = 0.60         # subspace contribution threshold
N_ESTIMATORS = 500          # reduced from 5000/1000 for memory
N_JOBS       = 8            # limit cores — leaves headroom
LABELS       = [0, 1, 2, 3, 4]
LABEL_NAMES  = ['foot', 'bike', 'bus', 'car', 'metro']

# ── DATA PATHS ────────────────────────────────────────────────────────────────
if DATASET == 'SMF2016':
    filepath = 'data/SMF2016.pkl'
else:
    filepath = 'data/Geolife.pkl'

# ── OUTPUT PATH ───────────────────────────────────────────────────────────────
output_dir = os.path.join(DATASET, 'class-subspace', CLASSIFIER,
                          f'voting-p{int(RHO*100)}')
os.makedirs(output_dir, exist_ok=True)

# ── MEMORY MONITOR ────────────────────────────────────────────────────────────
def log_memory(tag=''):
    mem = psutil.virtual_memory()
    print(f"  [MEM {tag}] "
          f"Used: {mem.used/1e9:.1f}GB / "
          f"Total: {mem.total/1e9:.1f}GB / "
          f"Available: {mem.available/1e9:.1f}GB")

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print(f"Loading {DATASET}...")
with open(filepath, 'rb') as f:
    X_train, X_test, Y_train, Y_test = joblib.load(f)

X_train = X_train[..., :4]
X_test  = X_test[..., :4]

print(f"Train shape: {X_train.shape}")
print(f"Test shape:  {X_test.shape}")
log_memory('after load')

# ── FEATURE ENGINEERING ───────────────────────────────────────────────────────
def fft_transform(data):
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

print("Computing FFT...")
x_train_fft, train_idx = top_n_fft_components(X_train, 10)
x_test_fft,  test_idx  = top_n_fft_components(X_test,  10)

train_idx = np.asarray([i + 1 for i in train_idx])
test_idx  = np.asarray([i + 1 for i in test_idx])

print("Computing time-domain statistics...")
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
freq_features = ["_".join(i)
                  for i in itertools.product(freq_features, top_n)]

x_train_fft = np.swapaxes(train_idx, 3, 2).reshape(train_idx.shape[0], -1)
x_test_fft  = np.swapaxes(test_idx,  3, 2).reshape(test_idx.shape[0],  -1)

x_train_fft = pd.DataFrame(x_train_fft, columns=freq_features)
x_test_fft  = pd.DataFrame(x_test_fft,  columns=freq_features)

X_train = pd.concat([X_train, x_train_fft], axis=1)
X_test  = pd.concat([X_test,  x_test_fft],  axis=1)

print(f"Feature matrix shape: {X_train.shape}")
log_memory('after feature engineering')

# Force garbage collection of intermediate arrays
del x_train_fft, x_test_fft, train_idx, test_idx
gc.collect()
log_memory('after gc')

# ── BASE MODEL DEFINITION ─────────────────────────────────────────────────────
def get_base_model():
    if CLASSIFIER == 'RF':
        return RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=20,           # limit depth — major memory saving
            min_samples_leaf=5,     # prevents overfitting
            n_jobs=N_JOBS,
            random_state=7
        )
    else:
        return XGBClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=N_JOBS,
            random_state=7,
            eval_metric='mlogloss',
            verbosity=0
        )

# ── STEP 1: TRAIN INITIAL MODEL FOR SHAP ─────────────────────────────────────
print(f"\nStep 1: Training initial {CLASSIFIER} for SHAP computation...")
log_memory('before initial model')

initial_model = get_base_model()
initial_model.fit(X_train, Y_train)
log_memory('after initial model fit')

# ── STEP 2: COMPUTE SHAP VALUES ───────────────────────────────────────────────
print("\nStep 2: Computing SHAP values...")
import shap

if CLASSIFIER == 'RF':
    explainer  = shap.TreeExplainer(initial_model)
    # Use a sample for SHAP if dataset is large — saves memory
    if len(X_train) > 30000:
        print(f"  Large dataset — using sample of 30000 for SHAP...")
        sample_idx = np.random.choice(len(X_train), 30000, replace=False)
        X_shap     = X_train.iloc[sample_idx]
        Y_shap     = (Y_train.iloc[sample_idx]
                      if hasattr(Y_train, 'iloc')
                      else Y_train[sample_idx])
    else:
        X_shap = X_train
        Y_shap = Y_train
    shap_values = explainer.shap_values(X_shap)
else:
    explainer = shap.TreeExplainer(initial_model)
    if len(X_train) > 30000:
        print(f"  Large dataset — using sample of 30000 for SHAP...")
        sample_idx  = np.random.choice(len(X_train), 30000, replace=False)
        X_shap      = X_train.iloc[sample_idx]
        Y_shap      = (Y_train.iloc[sample_idx]
                       if hasattr(Y_train, 'iloc')
                       else Y_train[sample_idx])
    else:
        X_shap = X_train
        Y_shap = Y_train
    shap_values = explainer.shap_values(X_shap)

log_memory('after SHAP computation')

# Save SHAP values
os.chdir(output_dir)
np.save('shap_values.npy', shap_values)
print("SHAP values saved.")

# ── STEP 3: SUBSPACE SELECTION ────────────────────────────────────────────────
print(f"\nStep 3: Selecting class subspaces (rho={RHO})...")

def create_shap_series(shap_values, label_names, column_names):
    if isinstance(shap_values, list):
        # RF returns list of arrays — one per class
        shap_array = np.array(shap_values)  # shape: (n_classes, n_samples, n_features)
    else:
        shap_array = shap_values
    if shap_array.shape[0] != len(label_names):
        shap_array = np.transpose(shap_array, (2, 0, 1))

    mean_abs_shap = np.mean(np.abs(shap_array), axis=1)
    shap_series_dict = {}
    for i, label in enumerate(label_names):
        shap_series_dict[label] = pd.Series(
            mean_abs_shap[i],
            index=column_names,
            name=f"{label}_features"
        )
    return shap_series_dict

def select_features_by_importance(series_dict, threshold_percent=0.60):
    selected_features_dict = {}
    for class_name, series in series_dict.items():
        sorted_series   = series.sort_values(ascending=False)
        total_importance = sorted_series.sum()
        threshold        = total_importance * threshold_percent
        cumulative       = 0
        selected         = []
        for feature, importance in sorted_series.items():
            if cumulative < threshold:
                cumulative += importance
                selected.append(feature)
            else:
                break
        selected_series = pd.Series(
            index=selected,
            data=sorted_series[selected]
        )
        selected_series.sort_values(ascending=True, inplace=True)
        selected_features_dict[class_name] = selected_series
    return selected_features_dict

# Use Y_shap for class-specific SHAP
Y_shap_arr = (Y_shap.values
              if hasattr(Y_shap, 'values')
              else np.array(Y_shap))

shap_series   = create_shap_series(shap_values, LABEL_NAMES,
                                    X_train.columns)
selected_feats = select_features_by_importance(shap_series, RHO)

# Save selected features
for class_name, series in selected_feats.items():
    feat_file = f'features_{class_name}.csv'
    series.to_csv(feat_file, header=['SHAP_importance'])
    print(f"  {class_name}: {len(series)} features → saved to {feat_file}")

# Free initial model and SHAP values from memory
del initial_model, shap_values, explainer
gc.collect()
log_memory('after subspace selection and cleanup')

# ── STEP 4: TRAIN CLASS-SPECIFIC MODELS SEQUENTIALLY ─────────────────────────
print(f"\nStep 4: Training class-specific {CLASSIFIER} models sequentially...")

class_name_to_int = {
    'foot': 0, 'bike': 1, 'bus': 2, 'car': 3, 'metro': 4
}

trained_models   = {}
feature_subsets  = {}

for class_name, feat_series in selected_feats.items():
    class_int = class_name_to_int[class_name]
    features  = feat_series.index.tolist()
    feature_subsets[class_int] = features

    print(f"\n  Training model for class '{class_name}' "
          f"(label={class_int}, "
          f"n_features={len(features)})...")
    log_memory(f'before {class_name} model')

    X_class = X_train[features]
    clf     = get_base_model()

    t0  = time.time()
    clf.fit(X_class, Y_train)
    elapsed = time.time() - t0

    trained_models[class_int] = (clf, features)
    print(f"  Done in {elapsed:.1f}s")
    log_memory(f'after {class_name} model')

    # Free X_class immediately
    del X_class
    gc.collect()

# ── STEP 5: PREDICT VIA SOFT VOTING ──────────────────────────────────────────
print("\nStep 5: Generating predictions via soft voting...")

all_proba = []
all_classes = None

for class_int, (clf, features) in trained_models.items():
    X_test_sel = X_test[features]
    proba      = clf.predict_proba(X_test_sel)
    all_proba.append(proba)
    if all_classes is None:
        all_classes = clf.classes_
    del X_test_sel
    gc.collect()

# Average probabilities across all class-specific models
avg_proba    = np.mean(all_proba, axis=0)
pred_indices = np.argmax(avg_proba, axis=1)
y_pred       = all_classes[pred_indices]

# Save predictions
predictions = pd.DataFrame({
    'true_label': Y_test,
    'prediction': y_pred
}).astype(int)
predictions.to_csv('predictions.csv', index=False)
np.save('predict-proba.npy', avg_proba)
print("predictions.csv and predict-proba.npy saved.")

# ── STEP 6: EVALUATE ──────────────────────────────────────────────────────────
print("\nStep 6: Evaluating...")

test_acc  = accuracy_score(Y_test, y_pred)
recall    = recall_score(Y_test, y_pred, average='weighted')
precision = precision_score(Y_test, y_pred, average='weighted')
f1        = f1_score(Y_test, y_pred, average='weighted')
roc       = roc_auc_score(Y_test, avg_proba,
                           average='weighted',
                           multi_class='ovr',
                           labels=LABELS)
bal_acc   = balanced_accuracy_score(Y_test, y_pred)
gmean     = geometric_mean_score(Y_test, y_pred,
                                  average='weighted',
                                  correction=0.001)
matthews  = matthews_corrcoef(Y_test, y_pred)
kappa     = cohen_kappa_score(Y_test, y_pred)

print(f"\nAccuracy:  {test_acc:.4f}")
print(f"ROC-AUC:   {roc:.4f}")
print(f"F1:        {f1:.4f}")

report = classification_report(Y_test, y_pred, labels=LABELS)
print(report)

# ── STEP 7: SAVE REPORT ───────────────────────────────────────────────────────
with open('report.txt', 'w') as f:
    f.write(f'Dataset:    {DATASET}\n')
    f.write(f'Classifier: {CLASSIFIER}\n')
    f.write(f'Rho:        {RHO}\n')
    f.write(f'N estimators: {N_ESTIMATORS}\n\n')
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

print("report.txt saved.")

# ── STEP 8: PLOTS ─────────────────────────────────────────────────────────────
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

print(f"\nAll done. Results saved to: {output_dir}")
log_memory('final')


#pip install psutil