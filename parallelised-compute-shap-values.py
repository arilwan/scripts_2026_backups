import os, joblib, time
import pandas as pd
import seaborn as sns
# import helpers as hp
import matplotlib.pyplot as plt
import shap, time
import numpy as np
import xgboost as xgb
from joblib import Parallel, delayed
import psutil

X_test = pd.read_csv('data/no-metro-testset.csv')
model_path ='data/no-metro-model.h5'
# Y_test = X_test.pop('mode')

def compute_shap_values(batch):
	print(f"Available memory: {psutil.virtual_memory().available / 1e9:.2f} GB")
	print(f'... batch size: {batch.shape}')
	return explainer.shap_values(batch)

def compute_shap_values_safe(batch):
	try:
		print(f'Processing batch size: {batch.shape}')
		return explainer.shap_values(batch)
	except Exception as e:
		print(f'Error in batch: {e}')
		return None

with open(model_path, 'rb') as file:
	model = joblib.load(file)

os.chdir('SMF2016/without-metro/5-features/')

#subset_indices = np.random.choice(X_test.shape[0], size=1000, replace=False)
#X_test_subset = X_test.iloc[subset_indices]

X_test_subset = X_test.iloc[:2000]

# X_train = pd.read_csv('geo-svm-train.csv')
print(f'Model features: {len(model.feature_importances_)}')
print(f'Test features: {X_test.shape}')
print(f'X_test_subset: {X_test_subset.shape}')

# Split test data into chunks
num_chunks = 50 # 16 cores
X_test_chunks = np.array_split(X_test_subset, num_chunks)

start = time.time()
print('\nComputing shap values...')
# print('\nComputing fasttreeshap values...')
#background_data = X_test.sample(100) # sample row for background
explainer = shap.TreeExplainer(model, )#background_data)
# explaining test...
print(f'\nExplaining hold-out on chunk sets...')

shap_values_chunks = Parallel(n_jobs=4)(
	delayed(compute_shap_values)(chunk) for chunk in X_test_chunks
	)
# Combine results
shap_values = np.vstack(shap_values_chunks)

print('shap values computed')
end = time.time()
print(f'Time taken: {end - start} sec')
print('shap values computed')

np.save('no-metro-shap_values_paralleized.npy', shap_values)
print("shaply values saved.")

print('Done..!')