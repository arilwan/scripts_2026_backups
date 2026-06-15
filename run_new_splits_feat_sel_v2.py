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
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from imblearn.metrics import geometric_mean_score
from xgboost import XGBClassifier
from boruta import BorutaPy
import shap
import psutil
import helpers as hp

np.random.seed(7)
random.seed(7)

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
RHO          = 0.60
N_ESTIMATORS = 500
N_JOBS       = max(1, os.cpu_count() - 4)
MI_THRESHOLD = 0.01
LABELS       = [0, 1, 2, 3, 4]
LABEL_NAMES  = ['foot', 'bike', 'bus', 'car', 'metro']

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

def get_sffs_model(classifier):
    """Smaller model for SFFS — full model is too slow for wrapper search."""
    if classifier == 'RF':
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=5,
            n_jobs=N_JOBS,
            random_state=7)
    else:
        return XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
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
        X_fft   = fft_transform(X)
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

    X_train = np.swapaxes(X_train, 3, 2).reshape(X_train.shape[0], -1)
    X_test  = np.swapaxes(X_test,  3, 2).reshape(X_test.shape[0],  -1)

    attr    = ['speed', 'accel', 'jerk', 'b-rate']
    stat    = ['min','max','mean','std','median',
               'mad','iqr','p25','p75','p85']
    td_cols = ["_".join(i) for i in itertools.product(attr, stat)]

    X_train = pd.DataFrame(X_train, columns=td_cols)
    X_test  = pd.DataFrame(X_test,  columns=td_cols)

    freq_feat = ['speed_fft','accel_fft','jerk_fft','b-rate_fft']
    top_n     = [f'top_{n+1}' for n in range(n_comp)]
    fq_cols   = ["_".join(i) for i in itertools.product(freq_feat, top_n)]

    x_tr_fft = np.swapaxes(tr_idx, 3, 2).reshape(tr_idx.shape[0], -1)
    x_te_fft = np.swapaxes(te_idx, 3, 2).reshape(te_idx.shape[0], -1)

    x_tr_fft = pd.DataFrame(x_tr_fft, columns=fq_cols)
    x_te_fft = pd.DataFrame(x_te_fft, columns=fq_cols)

    X_train = pd.concat([X_train, x_tr_fft], axis=1)
    X_test  = pd.concat([X_test,  x_te_fft], axis=1)

    return X_train, X_test

def fmt(seconds):
    """Format seconds as 'Xs (X.XXmin)'."""
    return f"{seconds:.1f}s ({seconds/60:.2f}min)"

def save_features_txt(features, filepath, header=''):
    """Save selected feature list to txt file."""
    with open(filepath, 'w') as f:
        if header:
            f.write(f'{header}\n')
            f.write(f'Number of features: {len(features)}\n\n')
        for feat in features:
            f.write(f'{feat}\n')

def evaluate_and_save(Y_test, y_pred, pred_prob,
                      output_dir, dataset, classifier,
                      method, split, timing):
    """
    Compute metrics and save results.

    timing : ordered dict of {stage_label: elapsed_seconds}.
             Must include a 'TOTAL' key as the last entry.
    """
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

        # ── Timing block ──────────────────────────────────────────
        f.write('Timing:\n')
        for stage, secs in timing.items():
            label = f'  {stage}:'
            f.write(f'{label:<45} {fmt(secs)}\n')
        f.write('\n')

        # ── Metrics ───────────────────────────────────────────────
        f.write(f'Test accuracy:\t\t {test_acc}\n')
        f.write(f'Recall:\t\t\t {recall}\n')
        f.write(f'Precision:\t\t {precision}\n')
        f.write(f'f1_score:\t\t {f1}\n')
        f.write(f'ROC AUC score:\t\t {roc}\n')
        f.write(f'Balanced accuracy:\t {bal_acc}\n')
        f.write(f'G-Mean:\t\t\t {gmean}\n')
        f.write(f'Matthews coef:\t\t {matthews}\n')
        f.write(f'Cohen Kappa:\t\t {kappa}\n')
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
    print(f"Dataset: {dataset} | Split: {split} | "
          f"Classifier: {classifier}")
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
    # METHOD 1: MI
    # Stages: [selection] MI scoring + threshold filter
    #         [training]  final model fit on selected features
    #         [inference] predict + predict_proba on test set
    # ════════════════════════════════════════════════════════════════
    print(f"\n--- MI ---")
    out_mi = f'new_splits/{dataset}/{split}/{classifier}/mi'
    os.makedirs(out_mi, exist_ok=True)

    # Stage 1: selection
    t_sel = time.time()
    print("  Computing MI scores...")
    mi_scores = mutual_info_classif(X_train, Y_train, random_state=7)
    mi_series = pd.Series(mi_scores, index=X_train.columns)
    mi_feats  = list(mi_series[mi_series >= MI_THRESHOLD].index)
    elapsed_mi_sel = time.time() - t_sel
    print(f"  MI selected {len(mi_feats)} features "
          f"in {fmt(elapsed_mi_sel)}")

    # Save selected features + scores
    save_features_txt(
        mi_feats,
        os.path.join(out_mi, 'mi_selected_features.txt'),
        header=f'MI Selected Features (threshold={MI_THRESHOLD})\n'
               f'Dataset: {dataset} | Split: {split} | '
               f'Classifier: {classifier}')
    mi_series.sort_values(ascending=False).to_csv(
        os.path.join(out_mi, 'mi_scores.csv'),
        header=['MI_score'])

    X_tr_mi = X_train[mi_feats]
    X_te_mi = X_test[mi_feats]

    # Stage 2: training
    t_train = time.time()
    model = get_model(classifier)
    model.fit(X_tr_mi, Y_train)
    elapsed_mi_train = time.time() - t_train

    # Stage 3: inference
    t_inf = time.time()
    y_pred    = model.predict(X_te_mi)
    pred_prob = model.predict_proba(X_te_mi)
    elapsed_mi_inf = time.time() - t_inf

    elapsed_mi_total = elapsed_mi_sel + elapsed_mi_train + elapsed_mi_inf

    roc_mi = evaluate_and_save(
        Y_test, y_pred, pred_prob,
        out_mi, dataset, classifier, 'MI', split,
        timing={
            'selection (MI scoring + filter)': elapsed_mi_sel,
            'training (final model)':          elapsed_mi_train,
            'inference (predict + proba)':     elapsed_mi_inf,
            'TOTAL':                           elapsed_mi_total,
        })

    del model, X_tr_mi, X_te_mi
    gc.collect()
    log_memory('after MI')

    # ════════════════════════════════════════════════════════════════
    # METHOD 2: BORUTA
    # Stages: [selection] BorutaPy fit (RF shadow-feature iterations)
    #         [training]  final model fit on confirmed features
    #         [inference] predict + predict_proba on test set
    # ════════════════════════════════════════════════════════════════
    print(f"\n--- Boruta ---")
    out_boruta = f'new_splits/{dataset}/{split}/{classifier}/boruta'
    os.makedirs(out_boruta, exist_ok=True)

    # Stage 1: selection
    t_sel = time.time()
    print("  Running Boruta...")
    rf_boruta  = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        n_jobs=N_JOBS,
        random_state=7)
    boruta_sel = BorutaPy(
        estimator=rf_boruta,
        n_estimators='auto',
        max_iter=50,
        random_state=7,
        verbose=0)
    boruta_sel.fit(X_train.values, Y_train)
    elapsed_boruta_sel = time.time() - t_sel

    boruta_feats     = list(X_train.columns[boruta_sel.support_])
    boruta_tentative = list(X_train.columns[boruta_sel.support_weak_])
    print(f"  Boruta confirmed: {len(boruta_feats)}, "
          f"tentative: {len(boruta_tentative)} "
          f"in {fmt(elapsed_boruta_sel)}")

    # Save selected features + ranking
    save_features_txt(
        boruta_feats,
        os.path.join(out_boruta, 'boruta_selected_features.txt'),
        header=f'Boruta Selected Features (confirmed only)\n'
               f'Dataset: {dataset} | Split: {split} | '
               f'Classifier: {classifier}\n'
               f'Tentative features: {len(boruta_tentative)}')
    pd.Series(boruta_sel.ranking_,
              index=X_train.columns).sort_values().to_csv(
        os.path.join(out_boruta, 'boruta_ranking.csv'),
        header=['Rank'])

    X_tr_bo = X_train[boruta_feats]
    X_te_bo = X_test[boruta_feats]

    # Stage 2: training
    t_train = time.time()
    model = get_model(classifier)
    model.fit(X_tr_bo, Y_train)
    elapsed_boruta_train = time.time() - t_train

    # Stage 3: inference
    t_inf = time.time()
    y_pred    = model.predict(X_te_bo)
    pred_prob = model.predict_proba(X_te_bo)
    elapsed_boruta_inf = time.time() - t_inf

    elapsed_boruta_total = (elapsed_boruta_sel
                            + elapsed_boruta_train
                            + elapsed_boruta_inf)

    roc_boruta = evaluate_and_save(
        Y_test, y_pred, pred_prob,
        out_boruta, dataset, classifier, 'Boruta', split,
        timing={
            'selection (BorutaPy fit)':     elapsed_boruta_sel,
            'training (final model)':       elapsed_boruta_train,
            'inference (predict + proba)':  elapsed_boruta_inf,
            'TOTAL':                        elapsed_boruta_total,
        })

    del model, X_tr_bo, X_te_bo, boruta_sel, rf_boruta
    gc.collect()
    log_memory('after Boruta')

    # ════════════════════════════════════════════════════════════════
    # METHOD 3: CLASS-SUBSPACE
    # Stages: [selection-a] small model fit (for SHAP)
    #         [selection-b] SHAP value computation
    #         [selection-c] subspace selection (rho cumulative threshold)
    #         [training]    5 class-specific model fits (reported per class)
    #         [inference]   soft-vote predict_proba across 5 models
    # ════════════════════════════════════════════════════════════════
    print(f"\n--- Class-Subspace ---")
    out_cs = (f'new_splits/{dataset}/{split}/'
              f'{classifier}/class_subspace')
    os.makedirs(out_cs, exist_ok=True)

    # Stage 1a: small model fit for SHAP
    t_shap_model = time.time()
    print("  Training initial model for SHAP...")
    log_memory('before initial model')
    if classifier == 'RF':
        shap_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            n_jobs=N_JOBS,
            random_state=7)
    else:
        shap_model = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            n_jobs=N_JOBS,
            random_state=7,
            verbosity=0)
    shap_model.fit(X_train, Y_train)
    elapsed_cs_shap_model = time.time() - t_shap_model
    log_memory('after initial model')
    print(f"  SHAP model trained in {fmt(elapsed_cs_shap_model)}")

    # Stage 1b: SHAP computation
    t_shap = time.time()
    print("  Computing SHAP values (sample=5000, approximate)...")
    SHAP_SAMPLE = 5000
    if len(X_train) > SHAP_SAMPLE:
        idx    = np.random.choice(len(X_train),
                                   SHAP_SAMPLE, replace=False)
        X_shap = X_train.iloc[idx]
    else:
        X_shap = X_train
    explainer   = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X_shap, approximate=True)
    elapsed_cs_shap = time.time() - t_shap
    log_memory('after SHAP')
    print(f"  SHAP computed in {fmt(elapsed_cs_shap)}")

    del shap_model, explainer
    gc.collect()

    # Stage 1c: subspace selection
    t_subspace = time.time()

    def create_shap_series(shap_vals, label_names, col_names):
        if isinstance(shap_vals, list):
            shap_arr = np.array(shap_vals)
        else:
            shap_arr = shap_vals
        if shap_arr.shape[0] != len(label_names):
            shap_arr = np.transpose(shap_arr, (2, 0, 1))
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

    shap_series    = create_shap_series(
        shap_values, LABEL_NAMES, X_train.columns)
    selected_feats = select_features(shap_series, RHO)
    elapsed_cs_subspace = time.time() - t_subspace

    del shap_values
    gc.collect()

    print(f"  Subspace selection done in {fmt(elapsed_cs_subspace)}")
    print(f"  Features selected per class:")
    all_cs_features = {}
    for cls, feats in selected_feats.items():
        print(f"    {cls}: {len(feats)} features")
        all_cs_features[cls] = feats
        save_features_txt(
            feats,
            os.path.join(out_cs, f'features_{cls}.txt'),
            header=f'Class-Subspace Features — class: {cls}\n'
                   f'Dataset: {dataset} | Split: {split} | '
                   f'Classifier: {classifier} | rho: {RHO}')

    with open(os.path.join(out_cs,
                            'cs_features_summary.txt'), 'w') as f:
        f.write(f'Class-Subspace Feature Selection Summary\n')
        f.write(f'Dataset: {dataset} | Split: {split} | '
                f'Classifier: {classifier} | rho: {RHO}\n\n')
        for cls, feats in all_cs_features.items():
            f.write(f'\n{cls} ({len(feats)} features):\n')
            for feat in feats:
                f.write(f'  {feat}\n')

    # Stage 2: training — 5 class-specific models, timed individually
    class_name_to_int = {
        'foot':0, 'bike':1, 'bus':2, 'car':3, 'metro':4
    }
    trained_models            = {}
    elapsed_cs_train_per_class = {}

    t_train_all = time.time()
    for cls_name, feats in selected_feats.items():
        cls_int = class_name_to_int[cls_name]
        print(f"  Training {cls_name} model "
              f"({len(feats)} features)...")
        log_memory(f'before {cls_name}')

        t_cls = time.time()
        X_cls = X_train[feats]
        clf   = get_model(classifier)
        clf.fit(X_cls, Y_train)
        elapsed_cs_train_per_class[cls_name] = time.time() - t_cls
        print(f"    done in "
              f"{fmt(elapsed_cs_train_per_class[cls_name])}")

        trained_models[cls_int] = (clf, feats)
        del X_cls
        gc.collect()
        log_memory(f'after {cls_name}')

    elapsed_cs_train = time.time() - t_train_all

    # Stage 3: inference — soft voting across 5 models
    t_inf = time.time()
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
    elapsed_cs_inf = time.time() - t_inf

    elapsed_cs_sel   = (elapsed_cs_shap_model
                        + elapsed_cs_shap
                        + elapsed_cs_subspace)
    elapsed_cs_total = (elapsed_cs_sel
                        + elapsed_cs_train
                        + elapsed_cs_inf)

    # Build per-class training entries for the report
    per_class_timing = {
        f'  training ({cls_name} model)': secs
        for cls_name, secs in elapsed_cs_train_per_class.items()
    }

    roc_cs = evaluate_and_save(
        Y_test, y_pred, avg_proba,
        out_cs, dataset, classifier, 'Class-Subspace', split,
        timing={
            'selection (SHAP model fit)':        elapsed_cs_shap_model,
            'selection (SHAP computation)':      elapsed_cs_shap,
            'selection (subspace rho filter)':   elapsed_cs_subspace,
            **per_class_timing,
            'training (all class models total)': elapsed_cs_train,
            'inference (soft-vote predict)':     elapsed_cs_inf,
            'TOTAL':                             elapsed_cs_total,
        })

    del trained_models, all_proba
    gc.collect()
    log_memory('after CS')

    # ════════════════════════════════════════════════════════════════
    # METHOD 4: SFFS  (last — slowest)
    # Stages: [selection] SFS.fit with internal 3-fold CV
    #         [training]  final full-size model fit on SFFS features
    #         [inference] predict + predict_proba on test set
    # ════════════════════════════════════════════════════════════════
    print(f"\n--- SFFS ---")
    out_sffs = f'new_splits/{dataset}/{split}/{classifier}/sffs'
    os.makedirs(out_sffs, exist_ok=True)
    print("  Running SFFS (may take long time to complete)...")

    # Stage 1: selection (includes all internal CV evaluations)
    t_sel = time.time()
    sffs_base_model = get_sffs_model(classifier)
    sfs = SFS(
        sffs_base_model,
        k_features='best',
        forward=True,
        floating=True,
        scoring='roc_auc_ovr_weighted',
        cv=3,
        n_jobs=N_JOBS,
        verbose=0)
    sfs.fit(X_train, Y_train)
    elapsed_sffs_sel = time.time() - t_sel

    sffs_feats = list(sfs.k_feature_names_)
    print(f"  SFFS selected {len(sffs_feats)} features "
          f"in {fmt(elapsed_sffs_sel)}")

    save_features_txt(
        sffs_feats,
        os.path.join(out_sffs, 'sffs_selected_features.txt'),
        header=f'SFFS Selected Features\n'
               f'Dataset: {dataset} | Split: {split} | '
               f'Classifier: {classifier}')

    X_tr_sffs = X_train[sffs_feats]
    X_te_sffs = X_test[sffs_feats]

    # Stage 2: training
    t_train = time.time()
    model = get_model(classifier)
    model.fit(X_tr_sffs, Y_train)
    elapsed_sffs_train = time.time() - t_train

    # Stage 3: inference
    t_inf = time.time()
    y_pred    = model.predict(X_te_sffs)
    pred_prob = model.predict_proba(X_te_sffs)
    elapsed_sffs_inf = time.time() - t_inf

    elapsed_sffs_total = (elapsed_sffs_sel
                          + elapsed_sffs_train
                          + elapsed_sffs_inf)

    roc_sffs = evaluate_and_save(
        Y_test, y_pred, pred_prob,
        out_sffs, dataset, classifier, 'SFFS', split,
        timing={
            'selection (SFS fit + 3-fold CV)': elapsed_sffs_sel,
            'training (final model)':          elapsed_sffs_train,
            'inference (predict + proba)':     elapsed_sffs_inf,
            'TOTAL':                           elapsed_sffs_total,
        })

    del model, X_tr_sffs, X_te_sffs, sfs, sffs_base_model
    gc.collect()
    log_memory('after SFFS')

    # ── RECORD RESULTS ────────────────────────────────────────────────────
    results.append({
        'Dataset':    dataset,
        'Split':      split,
        'Classifier': classifier,
        'MI':         roc_mi,
        'Boruta':     roc_boruta,
        'CS':         roc_cs,
        'SFFS':       roc_sffs,
    })

    print(f"\nSummary | MI={roc_mi:.4f} | "
          f"Boruta={roc_boruta:.4f} | "
          f"CS={roc_cs:.4f} | "
          f"SFFS={roc_sffs:.4f}")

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