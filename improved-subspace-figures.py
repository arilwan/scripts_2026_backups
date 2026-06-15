import os
import numpy as np
import pandas as pd
import joblib, random
from collections import Counter
import helpers as hp
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.fft import fft
import itertools
import seaborn as sns

sns.set()
np.random.seed(7)
random.seed(7)

mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'axes.grid.axis': 'x',
    'grid.linestyle': '--',
    'grid.alpha': 0.4,
    'grid.linewidth': 0.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

BAR_COLOR = '#2c5f8a'

# -- helper functions
def fft_transform(data):
    print(f'\tComputing fourier transform of input data ...')
    fourier = fft(data, axis=2)
    magnitude = np.abs(fourier)
    half_magnitude = my_array_slice(magnitude, 2)
    return half_magnitude

def my_array_slice(a, axis=1):
    l = a.shape[axis] // 2
    return a.take(range(l), axis=axis)

def top_n_fft_components(X, n_component=10):
    print(f'Top {n_component} FFT components...')
    X_fft = fft_transform(X)
    top_indices = np.argsort(X_fft, axis=2)[:, :, -n_component:]
    top_fft_components = np.take_along_axis(X_fft, top_indices, axis=2)
    top_fft_components = np.flip(top_fft_components, axis=2)
    return top_fft_components, top_indices

def create_shap_series(shap_values, label_names, columns_names):
    if shap_values.shape[0] != len(label_names):
        shap_values = np.transpose(shap_values, (2, 0, 1))
    shap_values = list(shap_values)
    shap_values_per_class = np.mean(np.abs(shap_values), axis=1)
    shap_series_dict = {}
    for i, label_name in enumerate(label_names):
        class_shap_values = shap_values_per_class[i]
        shap_series = pd.Series(class_shap_values, index=columns_names, name=f"{label_name}_features")
        shap_series_dict[label_name] = shap_series
    return shap_series_dict

def select_features_by_importance(series_dict, threshold_percent=0.85):
    selected_features_dict = {}
    for class_name, series in series_dict.items():
        sorted_series = series.sort_values(ascending=False)
        total_importance = sorted_series.sum()
        threshold = total_importance * threshold_percent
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

def plot_selected_features(selected_features_dict, label_names, filename='selected_features_pub.pdf'):
    num_classes = len(label_names)
    max_feats = max(len(selected_features_dict[c]) for c in label_names)

    # Compact height to fit two figures sideways on one landscape PDF page.
    # A landscape A4 page is ~11.7in tall; two figures + captions ~ 5in each.
    # Row height per feature kept small (0.18in) matching the original figure.
    fig_height = max(2.5, 0.18 * max_feats)
    fig_width  = 2.6 * num_classes   # ~13in total for 5 classes

    fig, axs = plt.subplots(
        1, num_classes,
        figsize=(fig_width, fig_height),
        sharex=True,
    )
    fig.subplots_adjust(bottom=0.12, wspace=0.7)

    for i, class_name in enumerate(label_names):
        ax = axs[i]
        series = selected_features_dict[class_name]
        n = len(series)

        ax.barh(range(n), series.values, color=BAR_COLOR, edgecolor='none', height=0.6)
        ax.set_yticks(range(n))
        ax.set_yticklabels(series.index, fontsize=6.5)
        ax.set_title(f'{class_name}  ({n})', fontsize=9, fontweight='bold', pad=3)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0, labelsize=6.5)
        ax.tick_params(axis='x', labelsize=6.5)

    fig.supxlabel("SHAP Importance", fontsize=8)

    plt.savefig(filename)
    print(f'Saved → {filename}')
    #plt.show()


# -- load data
filepath = 'data/features-instances.pkl'

with open(filepath, 'rb') as file:
    X_train, X_test, Y_train, Y_test = joblib.load(file)

dataset, algo = 'Geolife', 'RF'
os.chdir(dataset)
shap_values = np.load(f"xgb-shap-values.npy")

X_train = X_train[..., :4]
X_test  = X_test[..., :4]

if isinstance(Y_train, pd.Series):
    LABELS = list(Y_train.unique())
else:
    LABELS = list(set(np.ndarray.flatten(Y_train)))

NoClass = len(LABELS)
label_names = ['foot', 'bike', 'bus', 'car', 'metro']

x_train_fft, train_idx = top_n_fft_components(X_train, 10)
x_test_fft,  test_idx  = top_n_fft_components(X_test, 10)

train_idx = np.asarray([i + 1 for i in train_idx])
test_idx  = np.asarray([i + 1 for i in test_idx])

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
top_n = [f'top_{n+1}' for n in range(n_components)]
freq_features = ["_".join(i) for i in itertools.product(freq_features, top_n)]

x_train_fft = np.swapaxes(train_idx, 3, 2).reshape(train_idx.shape[0], -1)
x_test_fft  = np.swapaxes(test_idx,  3, 2).reshape(test_idx.shape[0],  -1)

x_train_fft = pd.DataFrame(x_train_fft, columns=freq_features)
x_test_fft  = pd.DataFrame(x_test_fft,  columns=freq_features)

X_train = pd.concat([X_train, x_train_fft], axis=1)
X_test  = pd.concat([X_test,  x_test_fft],  axis=1)

features_shap_series     = create_shap_series(shap_values, label_names, columns_names=X_train.columns)
selected_features_series = select_features_by_importance(features_shap_series, 0.6)

plot_selected_features(selected_features_series, label_names, filename='geo-fig7d.pdf')