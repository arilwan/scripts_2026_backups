import os, time
import numpy as np
import pandas as pd 
import joblib, random
from collections import Counter
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import FunctionTransformer
from imblearn.metrics import geometric_mean_score
from xgboost import XGBClassifier
import helpers as hp
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.fft import fft, fftfreq, fftshift
import itertools, matplotlib

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

sns.set()
plt.rcParams.update({'font.size': 18})
np.random.seed(7)
random.seed(7)

def select_columns(X, columns):
    # if columns is a Series of column names
    if isinstance(columns, pd.Series):
        columns = columns.index.tolist()
    return X[columns]

# -- helper functions..!
def fft_transform(data):
    print(f'\tComputing fourier transform of input data ...')
    fourier = fft(data, axis=2)
    magnitude = np.abs(fourier)
    # return half of FTT frequncies
    half_magnitude = my_array_slice(magnitude, 2)

    return half_magnitude

def my_array_slice(a, axis=1):
    l = a.shape[axis]//2
    return a.take(range(l), axis=axis)

def top_n_fft_components(X, n_component=10):
    print(f'Top {n_component} FFT components...')
    # Apply FFT along the third dimension
    X_fft = fft_transform(X)
    # Find the indices of the top n frequency components for each instance
    top_indices = np.argsort(X_fft, axis=2)[:, :, -n_component:]
    # Extract the top n frequency components for each instance
    top_fft_components = np.take_along_axis(X_fft, top_indices, axis=2)
    # Reverse the elements along the third dimension
    top_fft_components = np.flip(top_fft_components, axis=2)

    return top_fft_components, top_indices

def create_shap_series(shap_values, label_names, columns_names):
    # check shap_values shape
    if shap_values.shape[0] != len(label_names):
        shap_values = np.transpose(shap_values, (2,0,1))

    shap_values = list(shap_values)
    shap_values_per_class = np.mean(np.abs(shap_values), axis=1)
    shap_series_dict = {}

    for i, label_name in enumerate(label_names):
        class_shap_values = shap_values_per_class[i]
        series_name = f"{label_name}_features"
        shap_series = pd.Series(class_shap_values, index=columns_names, name=series_name)
        shap_series_dict[label_name] = shap_series

    return shap_series_dict

def select_features_by_importance(series_dict, threshold_percent=0.85):
    chosen_features_dict = {}

    for class_name, series in series_dict.items():
        # Sort the Series by importance in descending order
        sorted_series = series.sort_values(ascending=False)

        # Calculate the threshold for cumulative importance
        total_importance = sorted_series.sum()
        threshold = total_importance * threshold_percent

        # Initialize variables for cumulative importance and selected features
        cumulative_importance = 0
        selected_features = []

        # Iterate through sorted features and select those that contribute to the threshold
        for feature, importance in sorted_series.items():
            if cumulative_importance < threshold:
                cumulative_importance += importance
                selected_features.append(feature)
            else:
                break

        # Sort the selected features in ascending order and create a Pandas Series
        selected_series = pd.Series(index=selected_features, data=sorted_series[selected_features])
        selected_series.sort_values(ascending=True, inplace=True)

        chosen_features_dict[class_name] = selected_series

    return chosen_features_dict

def plot_selected_features(features_dict, model_names):
    num_classes = len(model_names)
    
    fig, axs = plt.subplots(1,num_classes, figsize=(5*num_classes, (3*num_classes)/2), constrained_layout=True, sharex='row')

    for i, class_name in enumerate(model_names):
        chosen_features_series = features_dict[class_name]
        ax = axs[i]
        ax.barh(chosen_features_series.index, chosen_features_series.values)
        ax.set_title(f'{class_name} ({len(chosen_features_series)})', fontsize=20)
        ax.tick_params(axis='both', labelsize=18)

    # Set common xlabel
    fig.supylabel('Features', fontsize=20)
    fig.supxlabel('SHAP Importance', fontsize=22)

    # Save or show the plot
    # plt.tight_layout()
    plt.savefig('selected_features_plot.png', dpi=300)

def prepare_dataset(Xtrain, Xtest, n_fft_components=10):
    """
    Preprocess train/test datasets:
    - Keep first 4 features
    - Compute FFT and select top N components
    - Compute time-domain feature statistics
    - Return processed X_train, X_test DataFrames
    """
    # Keep only first 4 features
    trainset = Xtrain[..., :4]
    testset = Xtest[..., :4]
    
    # FFT computation
    trainset_fft, train_idx = top_n_fft_components(trainset, n_fft_components)
    testset_fft, test_idx = top_n_fft_components(testset, n_fft_components)
    
    # Convert indices from 1-based
    train_idx = np.asarray([i + 1 for i in train_idx])
    test_idx = np.asarray([i + 1 for i in test_idx])
    
    # Time-domain statistics
    trainset = hp.feature_statistics(trainset)
    testset = hp.feature_statistics(testset)
    
    # Reshape time-domain features
    trainset = np.swapaxes(trainset, 3, 2).reshape(trainset.shape[0], -1)
    testset  = np.swapaxes(testset, 3, 2).reshape(testset.shape[0], -1)
    
    # Time-domain feature names
    attr = ['speed', 'accel', 'jerk', 'b-rate']
    stat = ['min', 'max', 'mean', 'std', 'median', 'mad', 'iqr', 'p25', 'p75', 'p85']
    time_domain_feat_stat = ["_".join(i) for i in itertools.product(attr, stat)]
    
    trainset = pd.DataFrame(trainset, columns=time_domain_feat_stat)
    testset  = pd.DataFrame(testset, columns=time_domain_feat_stat)

    # Number of FFT components
    n_components = trainset_fft.shape[2]
    
    # FFT feature names
    freq_features = ['speed_fft', 'accel_fft', 'jerk_fft', 'b-rate_fft']
    top_n = [f'top_{i+1}' for i in range(n_components)]
    freq_features = ["_".join(i) for i in itertools.product(freq_features, top_n)]
    
    # Reshape FFT indices
    trainset_fft = np.swapaxes(train_idx, 3, 2).reshape(train_idx.shape[0], -1)
    testset_fft  = np.swapaxes(test_idx, 3, 2).reshape(test_idx.shape[0], -1)
    
    trainset_fft = pd.DataFrame(trainset_fft, columns=freq_features)
    testset_fft  = pd.DataFrame(testset_fft, columns=freq_features)
    
    # Concatenate time-domain + FFT features
    X_train_final = pd.concat([trainset, trainset_fft], axis=1)
    X_test_final  = pd.concat([testset, testset_fft], axis=1)
    
    return X_train_final, X_test_final

def load_dataset(filepath):
    with open(filepath, 'rb') as f:
        X_train, X_test, Y_train, Y_test = joblib.load(f)
    return X_train, X_test, Y_train, Y_test

def predict_and_save(model,X_test,y_test,dataset_name,output_dir="."):
    """
    Run predictions and save results for a dataset.
    """
    print(f"\nPredicting on {dataset_name} dataset...")

    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    # Save predictions
    predictions_df = pd.DataFrame({"true_label": y_test,"prediction": 
        y_pred }).astype(int)

    predictions_path = f"{output_dir}/{dataset_name}_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    # Save probabilities
    proba_path = f"{output_dir}/{dataset_name}_predict_proba.npy"
    np.save(proba_path, y_proba)

    return y_pred, y_proba

def evaluate_predictions(y_true,y_pred, y_pred_prob, labels,
    average="weighted", gmean_correction=0.001 ):
    """
    Evaluate classification predictions and return metrics in a dict.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average=average),
        "recall": recall_score(y_true, y_pred, average=average),
        "precision": precision_score(y_true, y_pred, average=average),
        "gmean": geometric_mean_score(
            y_true, y_pred, average=average,
            correction=gmean_correction ),
        "roc_auc": roc_auc_score(y_true, y_pred_prob,
            average=average, multi_class="ovr", labels=labels)
    }
    return metrics

def plot_evaluation_reports(y_true, y_pred, labels,
    label_names, dataset_name, output_prefix=""):
    """
    Generate classification report and confusion matrix plots.
    """
    print(f"\nClassification report: {dataset_name}")

    # Classification report (text)
    report = classification_report(y_true, y_pred, labels=labels)

    # Confusion matrix
    conf_mat = confusion_matrix(y_true, y_pred, labels=labels)

    # File prefix
    prefix = f"{output_prefix}{dataset_name}_" if output_prefix else f"{dataset_name}_"

    # Plot classification report
    hp.plot_classification_report(report,
        file=f"{prefix}classification_report",
        title=f"{dataset_name} Classification Report"
    )

    # Confusion matrices
    hp.plot_confusion_matrix(conf_mat, classes=np.asarray(label_names),
        normalize=True, file=f"{prefix}confusion_matrix_normalized",
        title=f"{dataset_name} Normalized Confusion Matrix"
    )

    hp.plot_confusion_matrix(conf_mat, classes=np.asarray(label_names),
        normalize=False, file=f"{prefix}confusion_matrix",
        title=f"{dataset_name} Confusion Matrix"
    )

    hp.plot_confusion_matrix_no_color(conf_mat,
        classes=np.asarray(label_names), normalize=False,
        file=f"{prefix}confusion_matrix_no_color",
        title=f"{dataset_name} Confusion Matrix"
    )

    return report, conf_mat

def save_text_report( filepath, metrics, confusion_matrix,
    classification_report_text, dataset_name=None):
    """
    Save evaluation results to a text file.
    """
    with open(filepath, "w") as f:
        if dataset_name:
            f.write(f"{dataset_name} Evaluation Report\n")
            f.write("=" * 40 + "\n\n")

        f.write(f"Test accuracy:\t\t{metrics['accuracy']:.6f}\n")
        f.write(f"Recall:\t\t\t{metrics['recall']:.6f}\n")
        f.write(f"Precision:\t\t{metrics['precision']:.6f}\n")
        f.write(f"F1-score:\t\t{metrics['f1']:.6f}\n")
        f.write(f"ROC AUC score:\t\t{metrics['roc_auc']:.6f}\n")
        f.write(f"G-Mean:\t\t\t{metrics['gmean']:.6f}\n\n")

        f.write("Confusion Matrix:\n")
        f.write(str(confusion_matrix))
        f.write("\n\n")

        f.write("Classification Report:\n")
        f.write(classification_report_text)
        f.write("\n")

# load dataset
smf_train_x, smf_test_x, smf_train_y, smf_test_y = load_dataset('data/features-instances.pkl')
geo_train_x, geo_test_x, geo_train_y, geo_test_y = load_dataset('data/combined-geo.pkl')

# feature rextraction
smf_train_x, smf_test_x = prepare_dataset(smf_train_x, smf_test_x)
geo_train_x, geo_test_x = prepare_dataset(geo_train_x, geo_test_x)

# checking label types
if isinstance(smf_train_y, pd.Series):
    LABELS = list(smf_train_y.unique())
else:
    LABELS = list(set(np.ndarray.flatten(smf_train_y)))

NoClass = len(LABELS)
label_names = ['foot', 'bike', 'bus', 'car', 'metro']

smf_rf_shap = np.load('SMF2016/rf-shap-values.npy')
smf_xgb_shap = np.load('SMF2016/xgb-shap-values.npy')
geo_rf_shap = np.load('Geolife/rf-shap-values.npy')
geo_xgb_shap = np.load('Geolife/xgb-shap-values.npy')

smf_train_x_reduced = smf_train_x[:smf_rf_shap.shape[0]]
geo_train_x_reduced = geo_train_x[:geo_rf_shap.shape[0]]
# labels
smf_train_y_reduced = smf_train_y[:smf_rf_shap.shape[0]]
geo_train_y_reduced = geo_train_y[:geo_rf_shap.shape[0]]

# final merged dataset
X_merged = pd.concat([smf_train_x_reduced, geo_train_x_reduced],
    axis=0, ignore_index=True)
y_merged = np.concatenate([smf_train_y_reduced, geo_train_y_reduced],
    axis=0)

# class distribution
hp.class_distrib(y_merged)

# shap values for merged dataset
rf_shap_merged = np.concatenate([smf_rf_shap, geo_rf_shap],
    axis=0 )
xgb_shap_merged = np.concatenate([np.transpose(smf_xgb_shap, (1,2,0)), geo_xgb_shap], 
    axis=0 )

print('\nModel fit...')
model = RandomForestClassifier(n_estimators=5000, verbose=0, n_jobs=-1) 
# model = XGBClassifier(n_estimators=1000)

dataset, algo = 'merged', 'RF'
features_shap_series = create_shap_series(rf_shap_merged, 
    label_names, columns_names=X_merged.columns)
selected_features_series = select_features_by_importance(features_shap_series, 0.6)

# -- best feature subsets for each class
class_name_to_int = {'foot': 0, 'bike': 1, 'bus': 2, 'car': 3, 'metro': 4}

# Create a new dictionary with integer keys
feature_subsets = {class_name_to_int[class_name]: selected_series 
                     for class_name, selected_series in selected_features_series.items()}

# base classifiers with feature subsets
classifiers = []
for class_label, features in feature_subsets.items():

    base_model = clone(model)
    
    # select features, then apply the unique model
    pipeline = Pipeline([
        ('feature_selection', FunctionTransformer(select_columns, kw_args={'columns': features})),
        ('classifier', base_model)
    ])
    
    classifiers.append(('model_' + str(class_label), pipeline))


ensemble_type = 'stacking' # stacking or voting
# change dir
os.chdir(f'{dataset}/{algo}')
if not os.path.exists(ensemble_type):
    os.mkdir(ensemble_type)
os.chdir(ensemble_type)

# model ensemble 
ensemble = VotingClassifier(estimators=classifiers, voting='soft')
# ensemble = StackingClassifier(estimators=classifiers,final_estimator=model) # doesn't work for RF - execessive memory usage

ensemble.fit(X_merged, y_merged)

# predict_and_save(model,X_test,y_test,dataset_name,output_dir=".")
smf_pred, smf_pred_prob = predict_and_save(ensemble, smf_test_x, smf_test_y, 'smf')
geo_pred, geo_pred_prob = predict_and_save(ensemble, geo_test_x, geo_test_y, 'geo')

# evaluations
smf_metrics = evaluate_predictions(smf_test_y, smf_pred,
    smf_pred_prob, labels=LABELS)
geo_metrics = evaluate_predictions(geo_test_y, geo_pred,
    geo_pred_prob, labels=LABELS)

# reporta and plots
smf_report, smf_conf = plot_evaluation_reports(smf_test_y,
    smf_pred, labels=LABELS, label_names=label_names,
    dataset_name="smf")
geo_report, geo_conf = plot_evaluation_reports(geo_test_y,
    geo_pred, labels=LABELS, label_names=label_names,
    dataset_name="geo")

# plot the chosen features
plot_selected_features(selected_features_series, label_names)

save_text_report(filepath="smf_report.txt", metrics=smf_metrics,
    confusion_matrix=smf_conf, classification_report_text=smf_report,
    dataset_name="SMF")

save_text_report(filepath="geo_report.txt", metrics=geo_metrics,
    confusion_matrix=geo_conf, classification_report_text=geo_report,
    dataset_name="Geolife")
