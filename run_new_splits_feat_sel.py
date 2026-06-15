import os, time, gc, random, joblib, itertools
import numpy as np
import pandas as pd
from scipy.fft import fft
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, balanced_accuracy_score,
                             matthews_corrcoef, cohen_kappa_score)
from sklearn.feature_selection import mutual_info_classif
from imblearn.metrics import geometric_mean_score
from xgboost import XGBClassifier
from boruta import BorutaPy
import shap, fasttreeshap
import psutil
import helpers as hp

np.random.seed(7)
random.seed(7)

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
RHO          = 0.60
N_ESTIMATORS = 500
#N_JOBS       = 8
N_JOBS = max(1, os.cpu_count() - 4)  # leaves 4 free on any machine
MI_THRESHOLD = 0.01
LABELS       = [0, 1, 2, 3, 4]
LABEL_NAMES  = ['foot', 'bike', 'bus', 'car', 'metro']

# SFFS features from original splits — reused for new splits
SFFS_FEATURES = {
    'SMF2016': {
        'RF': ['speed_max', 'speed_median', 'speed_p25', 'speed_p75',
                'speed_p85', 'accel_mean', 'accel_mad', 'jerk_mean', 
                'jerk_median', 'b-rate_std', 'b-rate_mad', 'b-rate_p25',
                'speed_fft_top_3', 'speed_fft_top_5', 'speed_fft_top_7',
                'speed_fft_top_10', 'accel_fft_top_3', 'accel_fft_top_5', 
                'accel_fft_top_8', 'accel_fft_top_9', 'accel_fft_top_10', 
                'b-rate_fft_top_4', 'b-rate_fft_top_6', 'b-rate_fft_top_10'],

        'XGB': ['speed_max', 'speed_mean', 'speed_iqr', 'speed_p75',
               'speed_p85', 'accel_min', 'accel_max', 'accel_mean',
               'accel_mad', 'accel_iqr', 'accel_p75', 'jerk_max',
               'jerk_median', 'jerk_mad', 'jerk_iqr', 'jerk_p25',
               'jerk_p75', 'jerk_p85', 'b-rate_min', 'b-rate_max',
               'b-rate_mean', 'b-rate_std', 'b-rate_median',
               'b-rate_mad', 'b-rate_iqr', 'b-rate_p25', 'b-rate_p75',
               'b-rate_p85', 'speed_fft_top_2', 'speed_fft_top_3',
               'speed_fft_top_4', 'speed_fft_top_6', 'speed_fft_top_7',
               'speed_fft_top_8', 'speed_fft_top_9', 'speed_fft_top_10',
               'accel_fft_top_3', 'accel_fft_top_6', 'accel_fft_top_7',
               'accel_fft_top_8', 'accel_fft_top_9', 'accel_fft_top_10',
               'jerk_fft_top_2', 'jerk_fft_top_3', 'jerk_fft_top_7',
               'jerk_fft_top_8', 'jerk_fft_top_9', 'jerk_fft_top_10',
               'b-rate_fft_top_1', 'b-rate_fft_top_2', 'b-rate_fft_top_4',
               'b-rate_fft_top_6', 'b-rate_fft_top_8', 'b-rate_fft_top_9',
               'b-rate_fft_top_10']
    },
    'Geolife': {
        'RF':  ['speed_min', 'speed_max', 'speed_std', 'speed_median', 'speed_iqr',
                 'speed_p85', 'accel_min', 'accel_max', 'accel_mean', 'accel_std', 
                 'accel_median', 'accel_mad', 'accel_iqr', 'accel_p25', 'accel_p85', 
                 'jerk_max', 'jerk_std', 'jerk_mad', 'jerk_p85', 'b-rate_min', 'b-rate_max',
                  'b-rate_std', 'b-rate_median', 'b-rate_mad', 'speed_fft_top_10', 'accel_fft_top_6',
                   'accel_fft_top_8', 'accel_fft_top_10', 'jerk_fft_top_7', 'jerk_fft_top_9'],

        'XGB': ['speed_min', 'speed_max', 'speed_mean', 'speed_std', 'speed_median', 'speed_mad',
                 'speed_iqr', 'speed_p25', 'speed_p85', 'accel_min', 'accel_max', 'accel_mean',
                 'accel_median', 'accel_mad', 'accel_iqr', 'accel_p25', 'jerk_min', 'jerk_max', 
                 'jerk_p75', 'jerk_p85', 'b-rate_min', 'b-rate_max', 'b-rate_mean', 'b-rate_std', 
                 'b-rate_median', 'b-rate_p85', 'speed_fft_top_5', 'speed_fft_top_10', 'accel_fft_top_1', 
                 'accel_fft_top_5', 'accel_fft_top_7', 'accel_fft_top_9', 'accel_fft_top_10', 
                 'jerk_fft_top_2', 'jerk_fft_top_3', 'jerk_fft_top_7', 'jerk_fft_top_8', 'jerk_fft_top_10',
                 'b-rate_fft_top_1', 'b-rate_fft_top_6', 'b-rate_fft_top_7', 'b-rate_fft_top_10']
    }
}

# ── EXPERIMENTS TO RUN ────────────────────────────────────────────────────────
EXPERIMENTS = [
    {'dataset': 'SMF2016', 'split': 'first_half',  'classifier': 'RF'},
    {'dataset': 'SMF2016', 'split': 'first_half',  'classifier': 'XGB'},
    {'dataset': 'SMF2016', 'split': 'second_half', 'classifier': 'RF'},
    {'dataset': 'SMF2016', 'split': 'second_half', 'classifier': 'XGB'},
    {'dataset': 'Geolife', 'split': 'first_half',  'classifier': 'RF'},
    {'dataset': 'Geolife', 'split': 'first_half',  'classifier': 'XGB'},
    {'dataset': 'Geolife', 'split': 'second_half', 'classifier': 'RF'},
    {'dataset': 'Geolife', 'split': 'second_half', 'classifier': 'XGB'},
]

# ── HELPERS ───────────────────────────────────────────────────────────────────
def log_memory(tag=''):
    mem = psutil.virtual_memory()
    print(f"  [MEM {tag}] Used:{mem.used/1e9:.1f}GB "
          f"Avail:{mem.available/1e9:.1f}GB")

def get_model(classifier):
    if classifier == 'RF':
        return RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=20,
            min_samples_leaf=5,
            n_jobs=N_JOBS,
            random_state=7)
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
            verbosity=0)

def engineer_features(X_train, X_test):
    """Full feature engineering pipeline."""
    X_train = X_train[..., :4]
    X_test  = X_test[..., :4]

    def fft_transform(data):
        fourier   = fft(data, axis=2)
        magnitude = np.abs(fourier)
        l = magnitude.shape[2] // 2
        return magnitude.take(range(l), axis=2)

    def top_n_fft(X, n=10):
        X_fft = fft_transform(X)
        top_idx = np.argsort(X_fft, axis=2)[:, :, -n:]
        top_fft = np.take_along_axis(X_fft, top_idx, axis=2)
        return np.flip(top_fft, axis=2), top_idx

    x_tr_fft, tr_idx = top_n_fft(X_train)
    x_te_fft, te_idx = top_n_fft(X_test)

    tr_idx = np.asarray([i + 1 for i in tr_idx])
    te_idx = np.asarray([i + 1 for i in te_idx])

    X_train = hp.feature_statistics(X_train)
    X_test  = hp.feature_statistics(X_test)

    n_comp = x_tr_fft.shape[2]

    X_train = np.swapaxes(X_train, 3,2).reshape(X_train.shape[0], -1)
    X_test  = np.swapaxes(X_test,  3,2).reshape(X_test.shape[0],  -1)

    attr = ['speed', 'accel', 'jerk', 'b-rate']
    stat = ['min','max','mean','std','median',
            'mad','iqr','p25','p75','p85']
    td_cols = ["_".join(i) for i in itertools.product(attr, stat)]

    X_train = pd.DataFrame(X_train, columns=td_cols)
    X_test  = pd.DataFrame(X_test,  columns=td_cols)

    freq_feat = ['speed_fft','accel_fft','jerk_fft','b-rate_fft']
    top_n     = [f'top_{n+1}' for n in range(n_comp)]
    fq_cols   = ["_".join(i) for i in itertools.product(freq_feat, top_n)]

    x_tr_fft = np.swapaxes(tr_idx,3,2).reshape(tr_idx.shape[0],-1)
    x_te_fft = np.swapaxes(te_idx,3,2).reshape(te_idx.shape[0],-1)

    x_tr_fft = pd.DataFrame(x_tr_fft, columns=fq_cols)
    x_te_fft = pd.DataFrame(x_te_fft, columns=fq_cols)

    X_train = pd.concat([X_train, x_tr_fft], axis=1)
    X_test  = pd.concat([X_test,  x_te_fft], axis=1)

    return X_train, X_test

def evaluate_and_save(Y_test, y_pred, pred_prob,
                      output_dir, dataset, classifier,
                      method, split, elapsed=None):
    """Compute metrics and save results."""
    test_acc  = accuracy_score(Y_test, y_pred)
    recall    = recall_score(Y_test, y_pred, average='weighted')
    precision = precision_score(Y_test, y_pred, average='weighted')
    f1        = f1_score(Y_test, y_pred, average='weighted')
    roc       = roc_auc_score(Y_test, pred_prob,
                               average='weighted',
                               multi_class='ovr',
                               labels=LABELS)
    bal_acc   = balanced_accuracy_score(Y_test, y_pred)
    gmean     = geometric_mean_score(Y_test, y_pred,
                                      average='weighted',
                                      correction=0.001)
    matthews  = matthews_corrcoef(Y_test, y_pred)
    kappa     = cohen_kappa_score(Y_test, y_pred)
    report    = classification_report(Y_test, y_pred, labels=LABELS)

    print(f"  ROC-AUC: {roc:.4f} | Accuracy: {test_acc:.4f}")

    predictions = pd.DataFrame({
        'true_label': Y_test,
        'prediction': y_pred
    }).astype(int)
    predictions.to_csv(
        os.path.join(output_dir, 'predictions.csv'), index=False)
    np.save(os.path.join(output_dir, 'predict-proba.npy'), pred_prob)

    with open(os.path.join(output_dir, 'report.txt'), 'w') as f:
        f.write(f'Dataset:    {dataset}\n')
        f.write(f'Split:      {split}\n')
        f.write(f'Classifier: {classifier}\n')
        f.write(f'Method:     {method}\n\n')
        if elapsed is not None:
            f.write(f'Time:    {elapsed:.1f}s {elapsed/60:.2f}min\n')
        f.write('\n')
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

    return roc

# ── MAIN LOOP ─────────────────────────────────────────────────────────────────
results = []

for exp in EXPERIMENTS:
    dataset    = exp['dataset']
    split      = exp['split']
    classifier = exp['classifier']

    print(f"\n{'='*60}")
    print(f"Dataset: {dataset} | Split: {split} | Classifier: {classifier}")
    print(f"{'='*60}")

    # ── LOAD SPLIT DATA ───────────────────────────────────────────────────
    pkl_path = f'data/splits/{dataset}_{split}.pkl'
    with open(pkl_path, 'rb') as f:
        X_train_raw, X_test_raw, Y_train, Y_test = joblib.load(f)

    print(f"Train: {len(Y_train)}, Test: {len(Y_test)}")
    log_memory('after load')

    # ── FEATURE ENGINEERING ───────────────────────────────────────────────
    print("Engineering features...")
    X_train, X_test = engineer_features(X_train_raw, X_test_raw)
    del X_train_raw, X_test_raw
    gc.collect()
    print(f"Feature matrix: {X_train.shape}")
    log_memory('after features')

    # ════════════════════════════════════════════════════════════════
    # METHOD 1: SFFS (reuse original features)
    # ════════════════════════════════════════════════════════════════
    t0 = time.time()
    print(f"\n--- SFFS ---")
    sffs_feats = SFFS_FEATURES[dataset][classifier]

    if sffs_feats is not None:
        out_sffs = f'new_splits/{dataset}/{split}/{classifier}/sffs'
        os.makedirs(out_sffs, exist_ok=True)

        X_tr_sffs = X_train[sffs_feats]
        X_te_sffs = X_test[sffs_feats]

        model = get_model(classifier)
         #t0 = time.time()
        model.fit(X_tr_sffs, Y_train)
        elapsed_sffs = time.time() - t0
        y_pred    = model.predict(X_te_sffs)
        pred_prob = model.predict_proba(X_te_sffs)

        roc_sffs = evaluate_and_save(Y_test, y_pred, pred_prob,
                                      out_sffs, dataset,
                                      classifier, 'SFFS', split, elapsed_sffs)
        del model, X_tr_sffs, X_te_sffs
        gc.collect()
    else:
        print("  SFFS features not provided — skipping.")
        roc_sffs = None

    # ════════════════════════════════════════════════════════════════
    # METHOD 2: MI
    # ════════════════════════════════════════════════════════════════
    t0 = time.time()
    print(f"\n--- MI ---")
    out_mi = f'new_splits/{dataset}/{split}/{classifier}/mi'
    os.makedirs(out_mi, exist_ok=True)

    print("  Computing MI scores...")
    mi_scores = mutual_info_classif(X_train, Y_train,
                                     random_state=7, )
    mi_series  = pd.Series(mi_scores, index=X_train.columns)
    mi_feats   = list(mi_series[mi_series >= MI_THRESHOLD].index)
    print(f"  MI selected {len(mi_feats)} features")

    X_tr_mi = X_train[mi_feats]
    X_te_mi = X_test[mi_feats]

    model = get_model(classifier)
    #t0 = time.time()
    model.fit(X_tr_mi, Y_train)
    elapsed_mi = time.time() - t0
    y_pred    = model.predict(X_te_mi)
    pred_prob = model.predict_proba(X_te_mi)

    roc_mi = evaluate_and_save(Y_test, y_pred, pred_prob,
                                out_mi, dataset,
                                classifier, 'MI', split, elapsed_mi)
    del model, X_tr_mi, X_te_mi
    gc.collect()
    log_memory('after MI')

    # ════════════════════════════════════════════════════════════════
    # METHOD 3: BORUTA
    # ════════════════════════════════════════════════════════════════
    t0 = time.time()
    print(f"\n--- Boruta ---")
    out_boruta = f'new_splits/{dataset}/{split}/{classifier}/boruta'
    os.makedirs(out_boruta, exist_ok=True)

    rf_boruta = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        n_jobs=N_JOBS,
        random_state=7)

    boruta_sel = BorutaPy(
        estimator=rf_boruta,
        n_estimators='auto',
        max_iter=50,        # reduced for speed on new splits
        random_state=7,
        verbose=0)

    print("  Running Boruta...")
    #t0 = time.time()
    boruta_sel.fit(X_train.values, Y_train)
    print(f"  Boruta done in {(time.time()-t0)/60:.1f} min")

    boruta_feats = list(X_train.columns[boruta_sel.support_])
    print(f"  Boruta selected {len(boruta_feats)} features")

    X_tr_bo = X_train[boruta_feats]
    X_te_bo = X_test[boruta_feats]

    model = get_model(classifier)
    t0 = time.time()
    model.fit(X_tr_bo, Y_train)
    elapsed_boruta = time.time() - t0
    y_pred    = model.predict(X_te_bo)
    pred_prob = model.predict_proba(X_te_bo)

    roc_boruta = evaluate_and_save(Y_test, y_pred, pred_prob,
                                    out_boruta, dataset,
                                    classifier, 'Boruta', split, elapsed_boruta)
    del model, X_tr_bo, X_te_bo, boruta_sel, rf_boruta
    gc.collect()
    log_memory('after Boruta')

    # ════════════════════════════════════════════════════════════════
    # METHOD 4: CLASS-SUBSPACE
    # ════════════════════════════════════════════════════════════════
    t0_cs = time.time()
    print(f"\n--- Class-Subspace ---")
    out_cs = f'new_splits/{dataset}/{split}/{classifier}/class_subspace'
    os.makedirs(out_cs, exist_ok=True)

    # Step 4a: Train initial model
    print("  Training initial model for SHAP...")
    log_memory('before initial model')
    initial_model = get_model(classifier)
    initial_model.fit(X_train, Y_train)
    log_memory('after initial model')

    # Step 4b: SHAP on sample
    print("  Computing SHAP values...")
    if len(X_train) > 20000:
        idx    = np.random.choice(len(X_train), 20000, replace=False)
        X_shap = X_train.iloc[idx]
        Y_shap = Y_train[idx]
    else:
        X_shap = X_train
        Y_shap = Y_train

    #if classifier == 'RF':
    #    explainer   = shap.TreeExplainer(initial_model)
    #    shap_values = explainer.shap_values(X_shap)
    #else:    # XGB
    #    explainer = fasttreeshap.TreeExplainer(initial_model, algorithm='auto', check_additivity=False)
    #    shap_values = explainer(X_shap).values
    
    explainer   = shap.TreeExplainer(initial_model)
    shap_values = explainer.shap_values(X_shap)
    log_memory('after SHAP')

    del initial_model, explainer
    gc.collect()

    # Step 4c: Subspace selection
    def create_shap_series(shap_vals, label_names, col_names):
        if isinstance(shap_vals, list):
            shap_arr = np.array(shap_vals)
        else:
            shap_arr = shap_vals
        if shap_arr.shape[0] != len(label_names):
            shap_arr = np.transpose(shap_arr, (2,0,1))
        mean_abs = np.mean(np.abs(shap_arr), axis=1)
        return {label: pd.Series(mean_abs[i], index=col_names)
                for i, label in enumerate(label_names)}

    def select_features(series_dict, rho):
        selected = {}
        for cls, series in series_dict.items():
            sorted_s   = series.sort_values(ascending=False)
            threshold  = sorted_s.sum() * rho
            cumulative = 0
            feats      = []
            for feat, imp in sorted_s.items():
                if cumulative < threshold:
                    cumulative += imp
                    feats.append(feat)
                else:
                    break
            selected[cls] = feats
        return selected

    shap_series    = create_shap_series(shap_values,
                                         LABEL_NAMES,
                                         X_train.columns)
    selected_feats = select_features(shap_series, RHO)

    del shap_values
    gc.collect()

    # Save selected features
    for cls, feats in selected_feats.items():
        with open(os.path.join(out_cs, f'features_{cls}.txt'), 'w') as f:
            f.write('\n'.join(feats))
    print(f"  Features selected per class: "
          f"{[len(v) for v in selected_feats.values()]}")

    # Step 4d: Train class-specific models sequentially
    class_name_to_int = {
        'foot':0, 'bike':1, 'bus':2, 'car':3, 'metro':4
    }
    trained_models = {}

    #t0_cs = time.time()
    for cls_name, feats in selected_feats.items():
        cls_int = class_name_to_int[cls_name]
        print(f"  Training {cls_name} model "
              f"({len(feats)} features)...")
        log_memory(f'before {cls_name}')

        X_cls = X_train[feats]
        clf   = get_model(classifier)
        clf.fit(X_cls, Y_train)
        trained_models[cls_int] = (clf, feats)

        del X_cls
        gc.collect()
        log_memory(f'after {cls_name}')
    elapsed_cs = time.time() - t0_cs

    # Step 4e: Predict
    print("  Generating predictions...")
    all_proba   = []
    all_classes = None

    for cls_int, (clf, feats) in trained_models.items():
        X_te_cls = X_test[feats]
        proba    = clf.predict_proba(X_te_cls)
        all_proba.append(proba)
        if all_classes is None:
            all_classes = clf.classes_
        del X_te_cls
        gc.collect()

    avg_proba    = np.mean(all_proba, axis=0)
    pred_indices = np.argmax(avg_proba, axis=1)
    y_pred       = all_classes[pred_indices]

    roc_cs = evaluate_and_save(Y_test, y_pred, avg_proba,
                                out_cs, dataset,
                                classifier, 'Class-Subspace', split, elapsed_cs)

    del trained_models, all_proba
    gc.collect()
    log_memory('after CS')

    # ── RECORD RESULTS ────────────────────────────────────────────────────
    results.append({
        'Dataset':    dataset,
        'Split':      split,
        'Classifier': classifier,
        'SFFS':       roc_sffs,
        'MI':         roc_mi,
        'Boruta':     roc_boruta,
        'CS':         roc_cs,
    })

    print(f"\nSummary: SFFS={roc_sffs:.4f} | "
          f"MI={roc_mi:.4f} | "
          f"Boruta={roc_boruta:.4f} | "
          f"CS={roc_cs:.4f}")

    # Free all data for this experiment
    del X_train, X_test, Y_train, Y_test
    gc.collect()

# ── SAVE SUMMARY ──────────────────────────────────────────────────────────────
results_df = pd.DataFrame(results)
results_df.to_csv('new_splits_results.csv', index=False)
print("\n" + "="*60)
print("ALL EXPERIMENTS COMPLETE")
print("="*60)
print(results_df.to_string())
print("\nResults saved to new_splits_results.csv")