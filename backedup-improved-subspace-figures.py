import os, time, re
import numpy as np
import pandas as pd 
import joblib, random
from collections import Counter
import helpers as hp
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.fft import fft, fftfreq, fftshift
import itertools, matplotlib

sns.set()
np.random.seed(7)
random.seed(7)

# ---------------------------------------------------
# Springer-quality matplotlib settings
# ---------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ---------------------------------------------------
# Clean feature names for publication readability
# ---------------------------------------------------
def clean_feature_name(s):

    # -----------------------------------------
    # Convert FFT naming
    # Example:
    # speed_fft_top_10 -> speed-frq-10
    # -----------------------------------------
    s = re.sub(
        r'_fft_top_(\d+)',
        r'-fft-\1',
        s
    )

    # -----------------------------------------
    # Replace remaining underscores
    # -----------------------------------------
    s = s.replace('_', '-')

    return s

# =====================================================
# PUBLICATION-QUALITY SHAP FEATURE PLOT
# =====================================================
def plot_selected_features(selected_features_dict,
                           model_names,
                           save_name='selected_features_plot'):

    num_classes = len(model_names)

    # -------------------------------------------------
    # CREATE LANDSCAPE FIGURE
    # -------------------------------------------------
    fig, axs = plt.subplots(
        1,
        num_classes,
        figsize=(14, 3.8),
        sharex=True
    )

    if num_classes == 1:
        axs = [axs]

    # -------------------------------------------------
    # GLOBAL X-AXIS SCALE
    # Ensures fair comparison across subplots
    # -------------------------------------------------
    global_max = max(
        series.max()
        for series in selected_features_dict.values()
    )

    x_limit = global_max * 1.08

    # -------------------------------------------------
    # PLOT EACH CLASS
    # -------------------------------------------------
    for i, class_name in enumerate(model_names):

        ax = axs[i]

        # ---------------------------------------------
        # SORT FEATURES DESCENDING
        # ---------------------------------------------
        series = (
            selected_features_dict[class_name]
            .sort_values(ascending=False)
            .copy()
        )

        # ---------------------------------------------
        # CLEAN FEATURE LABELS
        # ---------------------------------------------
        series.index = [
            clean_feature_name(x)
            for x in series.index
        ]

        # ---------------------------------------------
        # HORIZONTAL BAR PLOT
        # ---------------------------------------------
        ax.barh(
            series.index,
            series.values,
            color='#4c72b0',
            edgecolor='#3b5a8a',
            linewidth=0.3
        )

        # ---------------------------------------------
        # COMMON X SCALE
        # ---------------------------------------------
        ax.set_xlim(0, x_limit)

        # ---------------------------------------------
        # TITLE
        # ---------------------------------------------
        ax.set_title(
            f'{class_name} ({len(series)})',
            pad=3
        )

        # ---------------------------------------------
        # GRID
        # ---------------------------------------------
        ax.grid(
            axis='x',
            alpha=0.25
        )

        # ---------------------------------------------
        # HIGHEST FEATURE AT TOP
        # ---------------------------------------------
        ax.invert_yaxis()

        # ---------------------------------------------
        # TICK SPACING
        # ---------------------------------------------
        ax.tick_params(
            axis='y',
            pad=1
        )

    # -------------------------------------------------
    # COMMON LABELS
    # -------------------------------------------------
    fig.supylabel(
        'Features',
        fontsize=8,
        x=0.005
    )

    fig.supxlabel(
        'SHAP Importance score',
        fontsize=8,
        y=0.03
    )

    # -------------------------------------------------
    # SPACING TUNING
    # -------------------------------------------------
    plt.subplots_adjust(
        left=0.07,
        right=0.995,
        top=0.88,
        bottom=0.16,
        wspace=0.4 # wspace=0.38
    )

    # -------------------------------------------------
    # SAVE FIGURES
    # -------------------------------------------------
    plt.savefig(
        f'{save_name}.pdf',
        bbox_inches='tight'
    )

    plt.savefig(
        f'{save_name}.png',
        dpi=600,
        bbox_inches='tight'
    )

    plt.show()
    plt.close()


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
    selected_features_dict = {}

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

        selected_features_dict[class_name] = selected_series

    return selected_features_dict

#  -- load data
filepath = 'data/features-instances.pkl'
geolife_filepath = "data/combined-geo.pkl" 

with open(filepath, 'rb') as file:
    X_train, X_test,Y_train, Y_test = joblib.load(file)

dataset, algo = 'Geolife', 'RF'
os.chdir(dataset)
shap_values = np.load(f"xgb-shap-values.npy")

# feature subsets
X_train = X_train[..., :4] #[0,1,2,3]] # 4- >gps-acc, 5-> stay_time
X_test  = X_test[..., :4]


# -- number of classes
if isinstance(Y_train, pd.Series):
    LABELS = list(Y_train.unique())
else:
    LABELS= list(set(np.ndarray.flatten(Y_train)))

NoClass = len(LABELS)
label_names = ['foot', 'bike', 'bus', 'car', 'metro']

# -- compute fft
x_train_fft, train_idx = top_n_fft_components(X_train, 10)
x_test_fft,  test_idx  = top_n_fft_components(X_test, 10) 

# indexing from 1
train_idx = [i + 1 for i in train_idx]
train_idx = np.asarray(train_idx)
test_idx = [i + 1 for i in test_idx]
test_idx = np.asarray(test_idx)

X_train = hp.feature_statistics(X_train)
X_test  = hp.feature_statistics(X_test)

# -- number of data points
n_components = x_train_fft.shape[2] 

X_train = np.swapaxes(X_train, 3,2).reshape(X_train.shape[0], -1)
X_test = np.swapaxes(X_test, 3,2).reshape(X_test.shape[0], -1)

# -- time-domain feature statistics df
attr = ['speed', 'accel', 'jerk', 'b-rate']
stat = ['min', 'max', 'mean', 'std', 'median', 'mad', 'iqr', 'p25', 'p75', 'p85']
time_domain_feat_stat = ["_".join(i) for i in itertools.product(attr, stat)]

X_train = pd.DataFrame(X_train, columns=time_domain_feat_stat)
X_test = pd.DataFrame(X_test, columns=time_domain_feat_stat)

freq_features = ['speed_fft', 'accel_fft', 'jerk_fft', 'b-rate_fft']
top_n = list()
for n in range(n_components):
    i = f'top_{n+1}'
    top_n.append(i)

freq_features = ["_".join(i) for i in itertools.product(freq_features, top_n)]

# -- NOTE: indices are used here NOT FFT values
x_train_fft = np.swapaxes(train_idx, 3,2).reshape(train_idx.shape[0], -1) 
x_test_fft = np.swapaxes(test_idx, 3,2).reshape(test_idx.shape[0], -1)

x_train_fft = pd.DataFrame(x_train_fft, columns=freq_features)
x_test_fft  = pd.DataFrame(x_test_fft, columns=freq_features)

#  processed dataset in dataframe
X_train = pd.concat([X_train, x_train_fft], axis=1)
X_test  = pd.concat([X_test, x_test_fft], axis=1)

features_shap_series = create_shap_series(shap_values, 
    label_names, columns_names=X_train.columns)
selected_features_series = select_features_by_importance(features_shap_series, 0.6)

# ---------------------------------------------------
# CALL PLOT FUNCTION
# ---------------------------------------------------
plot_selected_features(
    selected_features_series,
    label_names,
    save_name='fig7d'
)