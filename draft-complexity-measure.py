import numpy as np
import pandas as pd 
import joblib, random, time
import helpers as hp
from scipy.fft import fft
import itertools, os
from pymfe.mfe import MFE
from sklearn.model_selection import StratifiedKFold

# Measure the time
start_time = time.time()

# Load data
filepath = 'data/features-instances.pkl'
geolife_filepath = "data/Combined_Trips_Instances_With-trip-ID.pkl" # 
# Example data from your question
dataset = 'Geolife'
with open(filepath, 'rb') as file:
    X_train, X_test,Y_train, Y_test = joblib.load(file)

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

def process_partition(X,y,features, summary):
    """
    function to compute meta-features for each split
    """
    extractor = MFE(features=features, groups=["complexity"], summary=summary)
    extractor.fit(X,y)
    return extractor.extract()

def combine_results(partition_results):
    combined = {}
    for metrics, values in partition_results:
        for metric, value in zip(metrics, values):
            combined.setdefault(metric, []).append(value)
    return {metric: np.mean(values) for metric, values in combined.items()}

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

values_to_compute = ['f1',]# 'f2', 'n3', 't1']
# evaluation metrics of interest
measure_values = ['min', 'max', 'mean', 'sd']

# Open a file for writing (you can change the file path as needed)
os.chdir(dataset)
output_file = "complexity-measure.txt"

print("\nUsing StratifiedKFold...")
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
partition_results = [process_partition(X_train[train_idx], Y_train[train_idx],features=values_to_compute, 
    summary=measure_values) for train_idx, _ in skf.split(X_train,Y_train)]
#combine the results
final_results = combine_results(partition_results)

with open(output_file, 'w') as f:
    f.write("StratifiedKFold soln: \n")
    for metric, value in final_results.items():
        f.write(f"{metric} = {value}\n")

end_time = time.time()
execution_time = end_time - start_time
with open(output_file, 'a') as f:
    f.write(f"\nTime taken: \t {execution_time} seconds.")

print(f"Data written to {output_file} successfully.")
print(f"Execution time: {execution_time} seconds")