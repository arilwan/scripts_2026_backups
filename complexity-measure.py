import numpy as np
import joblib, random, time
import helpers as hp
from scipy.fft import fft
import itertools, os, logging
from pymfe.mfe import MFE
from sklearn.model_selection import StratifiedKFold
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# Measure the time
start_time = time.time()

# Load data
filepath = 'data/features-instances.pkl'
geolife_filepath = "data"#Combined_Trips_Instances_With-trip-ID.pkl" # 
# Example data from your question
dataset = 'Geolife'
destination = f'{dataset}/random-split/original' # random-split

with open(f'{geolife_filepath}/Combined_Trips_Instances_With-trip-ID.pkl', 'rb') as file:
  X_train, X_test, Y_train, Y_test, = joblib.load(file)

# with open(f'{geolife_filepath}/Geolife_train_resampled_exp3.pkl', 'rb') as file:
#    X_train, Y_train, = joblib.load(file)

input(f'given input shape: {X_train.shape}')
# feature subsets
X_train = X_train[..., :4] #[0,1,2,3]] # 4- >gps-acc, 5-> stay_time
X_test  = X_test[..., :4] #[0,1,2,3]]

def fft_transform(data):
    print(f'Computing fourier transform of input data ...')
    fourier = fft(data, axis=2)
    magnitude = np.abs(fourier)
    # return half of FTT frequncies
    half_magnitude = my_array_slice(magnitude, 2)

    return half_magnitude

def my_array_slice(a, axis=1):
    l = a.shape[axis]//2
    return a.take(range(l), axis=axis)

def top_n_fft_components(X, n_component=10):
    print(f'\tTop {n_component} FFT components...')
    # Apply FFT along the third dimension
    X_fft = fft_transform(X)
    # Find the indices of the top n frequency components for each instance
    top_indices = np.argsort(X_fft, axis=2)[:, :, -n_component:]
    # Extract the top n frequency components for each instance
    top_fft_components = np.take_along_axis(X_fft, top_indices, axis=2)
    # Reverse the elements along the third dimension
    top_fft_components = np.flip(top_fft_components, axis=2)

    return top_fft_components

def split_dataset(X, y, n_splits):
    """
    Split the data into n_splits smaller datasets.
    """
    logging.debug(f"Splitting data into chunks of size {n_splits}")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    split_X, split_y = [], []
    for train_index, label_index in skf.split(X, y):
        split_X.append(X[label_index])
        split_y.append(y[label_index])

    return split_X, split_y

def compute_meta_features(X, y, features, summary):
    """
    Compute meta-features for a given dataset partition.
    """
    logging.debug(f"Processing chunk of data...")
    extractor = MFE(features=features, groups=["complexity"], summary=summary)
    extractor.fit(X,y)

    return extractor.extract()

def average_results(results):
    """
    Average the results from multiple partitions.
    """
    features = results[0][0]
    summary_values = np.mean([result[1] for result in results], axis=0)

    return (features, summary_values)

x_train_fft = top_n_fft_components(X_train, 10) 
x_test_fft = top_n_fft_components(X_test, 10) 

X_train = hp.feature_statistics(X_train)
X_test  = hp.feature_statistics(X_test)

X_train = np.swapaxes(X_train, 3,2).reshape(X_train.shape[0], -1)
X_test = np.swapaxes(X_test, 3,2).reshape(X_test.shape[0], -1)

x_train_fft = np.swapaxes(x_train_fft, 3,2).reshape(x_train_fft.shape[0], -1)
x_test_fft = np.swapaxes(x_test_fft, 3,2).reshape(x_test_fft.shape[0], -1)

X_train = np.concatenate((X_train, x_train_fft), axis=1)
X_test = np.concatenate((X_test, x_test_fft), axis=1)
input(f'final input shape: {X_train.shape}')

# # now excluding the metro class
# train_mask, test_mask = Y_train != 4, Y_test != 4
# X_train = X_train[train_mask]
# Y_train = Y_train[train_mask]

# X_test = X_test[test_mask]
# Y_test = Y_test[test_mask]

input(f"Unique classes:\n{np.unique(Y_train, return_counts=True)}")

# concatenate data for random split:
X = np.concatenate((X_train, X_test), axis=0)
y = np.concatenate((Y_train, Y_test), axis=0)

X_train, X_test, Y_train, Y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
input(f"final random split shape: {X_train.shape, X_test.shape}")
print(f"Class distribution:\n ")
hp.class_distrib(Y_train)

if not os.path.exists(destination):
    os.mkdir(destination)
os.chdir(destination)

# data = load_iris()
# X_train = data.data
# Y_train = data.target

print(f"\nData size: \n {X_train.shape}")
# split the dataset
n_splits = 10 # number of splits
split_X, split_y = split_dataset(X_train, Y_train, n_splits)

# features to compute
values_to_compute = ['f1', 'f1v', 'f2', 'f3', 'f4']
# values_to_compute = ['f1', 'f2', 'f1v', 'f3', 'f4', 'n1','n2', 'n3','n4', 
#             'c1', 'c2','cls_coef', 'density',  'hubs', 'l1', 'l2', 'l3', 
#             'lsc', 't1', 't2', 't3', 't4']
# evaluation metrics of interest
measure_values =[]# ['min', 'max', 'mean', 'sd']
# compute meta-features for each partition
results = [compute_meta_features(X_part, y_part, features=values_to_compute,
    summary=measure_values) for X_part, y_part in zip(split_X, split_y)]
# combine the results
# final_features, final_summary = average_results(results)
final_results = average_results(results) 

# Open a file for writing (you can change the file path as needed)
output_file = "complexity-measure.txt"

# with open(output_file, 'w') as f:
#     for i in range(len(final_features)):
#         # Split variable name to get the group (e.g., 'f1', 'f2', 't1')
#         var_split = final_features[i].split('.')
#         group_name = var_split[0]
#         if i > 0 and var_split[0] != final_features[i - 1].split('.')[0]:
#             pass  # Next group summary
#         # Write variable name and value to file
#         f.write(f"{final_features[i]} = {final_summary[i]}\n")

end_time = time.time()
# Calculate the time taken
execution_time = end_time - start_time

# with open(output_file, 'a') as f:
#     f.write(f"\nTime taken: \t {execution_time} s.")

with open('feature-overlap.pkl', 'wb') as f:
    joblib.dump(final_results, f)

print(f"Data written to {output_file} successfully.")
print(f"Execution time: {execution_time} seconds")