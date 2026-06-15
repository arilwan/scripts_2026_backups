import os, time
import numpy as np
import pandas as pd 
import joblib, random
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
# from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from imblearn.metrics import geometric_mean_score
import helpers as hp
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.fft import fft
import itertools, matplotlib

# ----------------------------- GLOBAL SETTINGS -----------------------------
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
sns.set()
plt.rcParams.update({'font.size': 18})
np.random.seed(7)
random.seed(7)

# ----------------------------- UTIL FUNCTIONS -----------------------------
def select_columns(X, columns):
    if isinstance(columns, pd.Series):
        columns = columns.index.tolist()
    return X[columns]

def my_array_slice(a, axis=1):
    l = a.shape[axis]//2
    return a.take(range(l), axis=axis)

def fft_transform(data):
    print(f'\tComputing Fourier transform...')
    fourier = fft(data, axis=2)
    magnitude = np.abs(fourier)
    return my_array_slice(magnitude, axis=2)

def top_n_fft_components(X, n_component=10):
    print(f'Top {n_component} FFT components...')
    X_fft = fft_transform(X)
    top_indices = np.argsort(X_fft, axis=2)[:, :, -n_component:]
    top_fft_components = np.take_along_axis(X_fft, top_indices, axis=2)
    top_fft_components = np.flip(top_fft_components, axis=2)
    return top_fft_components, top_indices

def create_shap_series(shap_values, label_names, columns_names):
    if shap_values.shape[0] != len(label_names):
        shap_values = np.transpose(shap_values, (2,0,1))
    shap_values = list(shap_values)
    shap_values_per_class = np.mean(np.abs(shap_values), axis=1)
    shap_series_dict = {}
    for i, label_name in enumerate(label_names):
        class_shap_values = shap_values_per_class[i]
        shap_series_dict[label_name] = pd.Series(class_shap_values, index=columns_names, 
                                                 name=f"{label_name}_features")
    return shap_series_dict

def select_features_by_importance(series_dict, threshold_percent=0.85):
    selected_features_dict = {}
    for class_name, series in series_dict.items():
        sorted_series = series.sort_values(ascending=False)
        threshold = sorted_series.sum() * threshold_percent
        cumulative_importance = 0
        selected_features = []
        for feature, importance in sorted_series.items():
            if cumulative_importance < threshold:
                cumulative_importance += importance
                selected_features.append(feature)
            else:
                break
        selected_series = pd.Series(index=selected_features, data=sorted_series[selected_features])
        selected_series.sort_values(ascending=True, inplace=True)
        selected_features_dict[class_name] = selected_series
    return selected_features_dict

def plot_selected_features(selected_features_dict, model_names):
    fig, axs = plt.subplots(1, len(model_names), figsize=(5*len(model_names), (3*len(model_names))/2), 
                            constrained_layout=True, sharex='row')
    for i, class_name in enumerate(model_names):
        selected_features_series = selected_features_dict[class_name]
        ax = axs[i]
        ax.barh(selected_features_series.index, selected_features_series.values)
        ax.set_title(f'{class_name} ({len(selected_features_series)})', fontsize=20)
        ax.tick_params(axis='both', labelsize=18)
    fig.supylabel('Features', fontsize=20)
    fig.supxlabel('SHAP Importance', fontsize=22)
    plt.savefig('selected_features_plot.png', dpi=300)
    plt.close(fig) # <-- close figure ti free memory

# ----------------------------- DATA FUNCTIONS -----------------------------
def load_data(filepath):
    with open(filepath, 'rb') as file:
        X_train, X_test, Y_train, Y_test = joblib.load(file)
    return X_train[..., :4], X_test[..., :4], Y_train, Y_test  # select first 4 features

def prepare_data(X_train, X_test, top_n=10):
    # FFT components
    x_train_fft, train_idx = top_n_fft_components(X_train, top_n)
    x_test_fft, test_idx = top_n_fft_components(X_test, top_n)
    
    train_idx = np.asarray(train_idx + 1)
    test_idx = np.asarray(test_idx + 1)
    
    X_train_stats = hp.feature_statistics(X_train)
    X_test_stats  = hp.feature_statistics(X_test)
    
    n_components = x_train_fft.shape[2]
    
    X_train_stats = np.swapaxes(X_train_stats, 3,2).reshape(X_train_stats.shape[0], -1)
    X_test_stats  = np.swapaxes(X_test_stats, 3,2).reshape(X_test_stats.shape[0], -1)
    
    # Time-domain features
    attr = ['speed', 'accel', 'jerk', 'b-rate']
    stat = ['min', 'max', 'mean', 'std', 'median', 'mad', 'iqr', 'p25', 'p75', 'p85']
    time_domain_feat_stat = ["_".join(i) for i in itertools.product(attr, stat)]
    
    X_train_df = pd.DataFrame(X_train_stats, columns=time_domain_feat_stat)
    X_test_df  = pd.DataFrame(X_test_stats, columns=time_domain_feat_stat)
    
    # FFT indices as features
    freq_features = ['speed_fft', 'accel_fft', 'jerk_fft', 'b-rate_fft']
    top_n_names = [f'top_{i+1}' for i in range(n_components)]
    freq_features = ["_".join(i) for i in itertools.product(freq_features, top_n_names)]
    
    x_train_fft = np.swapaxes(train_idx, 3,2).reshape(train_idx.shape[0], -1)
    x_test_fft  = np.swapaxes(test_idx, 3,2).reshape(test_idx.shape[0], -1)
    
    x_train_fft = pd.DataFrame(x_train_fft, columns=freq_features)
    x_test_fft  = pd.DataFrame(x_test_fft, columns=freq_features)
    
    X_train_final = pd.concat([X_train_df, x_train_fft], axis=1)
    X_test_final  = pd.concat([X_test_df, x_test_fft], axis=1)
    
    return X_train_final, X_test_final

# ----------------------------- MODEL FUNCTIONS -----------------------------
def predict_model(X_train, Y_train, X_test, model, feature_subsets):
    classifiers = []
    for class_label, features in feature_subsets.items():
        base_model = clone(model)
        pipeline = Pipeline([
            ('feature_selection', FunctionTransformer(select_columns, kw_args={'columns': features})),
            ('classifier', base_model)
        ])
        classifiers.append((f'model_{class_label}', pipeline))
    
    ensemble = VotingClassifier(estimators=classifiers, voting='soft')
    start_time = time.time()
    ensemble.fit(X_train, Y_train)
    y_pred = ensemble.predict(X_test)
    y_prob = ensemble.predict_proba(X_test)
    end_time = time.time()
    
    print(f'Model prediction duration: {1000*(end_time-start_time):.2f} ms')
    return ensemble, y_pred, y_prob

def evaluate_model(Y_test, y_pred, y_prob, label_names):
    test_acc = accuracy_score(Y_test, y_pred)
    f1 = f1_score(Y_test, y_pred, average='weighted')
    recall = recall_score(Y_test, y_pred, average='weighted')
    precision = precision_score(Y_test, y_pred, average='weighted')
    gmean = geometric_mean_score(Y_test, y_pred, average='weighted', correction=0.001)
    roc = roc_auc_score(Y_test, y_prob, average='weighted', multi_class='ovr', labels=list(range(len(label_names))))
    
    ConfusionM = confusion_matrix(Y_test, y_pred, labels=list(range(len(label_names))))
    report = classification_report(Y_test, y_pred, labels=list(range(len(label_names))))
    
    return {
        'accuracy': test_acc,
        'f1': f1,
        'recall': recall,
        'precision': precision,
        'gmean': gmean,
        'roc': roc,
        'confusion_matrix': ConfusionM,
        'classification_report': report
    }

def plot_reports(report_dict, label_names, selected_features_series):
    hp.plot_classification_report(report_dict['classification_report'], 
                                  file='classification-report', title='Classification Report')
    hp.plot_confusion_matrix(report_dict['confusion_matrix'], classes=np.asarray(label_names), 
                             normalize=True, file='confusion_matrix_normalized', title='Normalized Confusion Matrix')
    hp.plot_confusion_matrix(report_dict['confusion_matrix'], classes=np.asarray(label_names), 
                             normalize=False, file='confusion_matrix', title='Confusion Matrix')
    hp.plot_confusion_matrix_no_color(report_dict['confusion_matrix'], classes=np.asarray(label_names), 
                                      normalize=False, file='confusion_matrix', title='Confusion Matrix')
    plot_selected_features(selected_features_series, label_names)
    plt.close('all') # <-- close all remaining open figures

def save_text_report(report_dict):
    with open("report.txt", "w") as f:
        f.write(f'\nTest accuracy: {report_dict["accuracy"]}')
        f.write(f'\nRecall: {report_dict["recall"]}')
        f.write(f'\nPrecision: {report_dict["precision"]}')
        f.write(f'\nF1-score: {report_dict["f1"]}')
        f.write(f'\nROC AUC: {report_dict["roc"]}')
        f.write(f'\nG-Mean: {report_dict["gmean"]}')
        f.write('\nConfusion Matrix:\n')
        f.write(str(report_dict['confusion_matrix']))
        f.write('\nClassification Report:\n')
        f.write(report_dict['classification_report'])

#==============================================
# ---                 USAGE                 ---
#==============================================

# ------------------- SETTINGS -------------------
dataset_path = 'data/features-instances.pkl' # 'data/combined-geo.pkl'
shap_path = 'SMF2016/xgb-shap-values.npy'
label_names = ['foot', 'bike', 'bus', 'car', 'metro']
# ---------------------- SETTINGS ----------------------
thresholds_to_run = [10, 15, 20, 25, 30, 35, 40, 45, 90, 95]  # percentages
existing_thresholds = list(range(50, 90, 5))  # already done
thresholds_to_run = [t for t in thresholds_to_run if t not in existing_thresholds]
base_dir = os.getcwd()
repo_dir = os.path.join(base_dir, 'row-sensitivity')  # navigate to repo
os.makedirs(repo_dir, exist_ok=True)

# ------------------- LOAD DATA -------------------
X_train_raw, X_test_raw, Y_train, Y_test = load_data(dataset_path)

# ------------------- PREPROCESS DATA -------------------
X_train, X_test = prepare_data(X_train_raw, X_test_raw, top_n=10)

# ------------------- LOAD SHAP VALUES -------------------
shap_values = np.load(shap_path)
input(f'ATTENTION..!\nShap values data shape: {shap_values.shape}')

# Align X_train with shap values
X_train = X_train.iloc[:shap_values.shape[0], :].copy()
Y_train = Y_train[:shap_values.shape[0]]

#  navigate
os.chdir(repo_dir)

# ---------------------- LOOP OVER THRESHOLDS ----------------------
for threshold in thresholds_to_run:
    print(f"\n--- Running for feature selection threshold: {threshold}% ---")
    
    # create subfolder for this threshold
    folder_name = f"p-{threshold}"
    os.makedirs(folder_name, exist_ok=True)
    
    # change working dir to threshold folder
    os.chdir(folder_name)
    
    # --- RUN PIPELINE ---
    # # Align X_train with shap values if needed
    # X_train_threshold = X_train.iloc[:shap_values.shape[0], :].copy()
    # Y_train_threshold = Y_train[:shap_values.shape[0]]
    
    # create SHAP series and select features
    features_shap_series = create_shap_series(shap_values, label_names, X_train.columns)
    selected_features_series = select_features_by_importance(features_shap_series, threshold_percent=threshold/100)
    
    # feature subsets
    class_name_to_int = {name: i for i, name in enumerate(label_names)}
    feature_subsets = {class_name_to_int[class_name]: selected_series 
                       for class_name, selected_series in selected_features_series.items()}
    
    # train model
    model = XGBClassifier(n_estimators=1000)
    # model = RandomForestClassifier(n_estimators=1000, n_jobs=-1, verbose=0)
    ensemble, y_pred, y_prob = predict_model(X_train, Y_train, X_test, model, feature_subsets)
    
    # evaluate
    report_dict = evaluate_model(Y_test, y_pred, y_prob, label_names)
    print(f"Threshold {threshold}% -> Accuracy: {report_dict['accuracy']:.4f}, ROC: {report_dict['roc']:.4f}")
    
    # save & plot
    pd.DataFrame({'true_label': Y_test, 'prediction': y_pred}).astype(int).to_csv('predictions.csv', index=False)
    np.save('predict-proba', y_prob)
    plot_reports(report_dict, label_names, selected_features_series)
    save_text_report(report_dict)
    
    # save feature subsets
    for cls, feats in feature_subsets.items():
        feats.to_csv(f"features_class_{cls}.csv")
    
    # return to repo base dir for next threshold
    os.chdir(repo_dir)

print("\nAll thresholds processed!")