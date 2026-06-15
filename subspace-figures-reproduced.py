import os, time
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
#plt.rcParams.update({'font.size': 18})
np.random.seed(7)
random.seed(7)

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

def plot_selected_features(selected_features_dict, model_names):
    num_classes = len(model_names)
    
    fig, axs = plt.subplots(1,num_classes, figsize=(5*num_classes, (3*num_classes)/2), constrained_layout=True, sharex='row')

    for i, class_name in enumerate(model_names):
        selected_features_series = selected_features_dict[class_name]
        ax = axs[i]
        ax.barh(selected_features_series.index, selected_features_series.values)
        ax.set_title(f'{class_name} ({len(selected_features_series)})', fontsize=20)
        ax.tick_params(axis='both', labelsize=18)

    # Set common xlabel
    fig.supylabel('Features', fontsize=20)
    fig.supxlabel('SHAP Importance', fontsize=22)

    # Save or show the plot
    plt.savefig('selected_features_plot.png', dpi=300)
    plt.show()

#  -- load data
filepath = 'data/features-instances.pkl'
geolife_filepath = "data/combined-geo.pkl" 

with open(filepath, 'rb') as file:
    X_train, X_test,Y_train, Y_test = joblib.load(file)

dataset, algo = 'SMF2016', 'RF'
os.chdir(dataset)
shap_values = np.load(f"rf-shap-values.npy")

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

# plot the chosen features
plot_selected_features(selected_features_series, label_names)
