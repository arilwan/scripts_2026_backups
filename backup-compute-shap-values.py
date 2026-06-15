import os, joblib, time
import pandas as pd
import seaborn as sns
# import helpers as hp
import matplotlib.pyplot as plt
import shap, time
import numpy as np
import xgboost as xgb
#from xgboost import Booster
#import fasttreeshap # https://github.com/linkedin/fasttreeshap 
#from skops.io import dump, load

# X_train = pd.read_csv('trainset.csv')
#os.chdir('data/5-classes')
#input(os.getcwd())
X_test = pd.read_csv('data/no-metro-testset.csv')
model_path ='data/no-metro-model.h5'
# Y_test = X_test.pop('mode')

# filepath1 = 'model.h5'   #'SMF2016/RF/top10-FFT-indices/model.h5'
# filepath2 = 'testset.csv'

with open(model_path, 'rb') as file:
	model = joblib.load(file)

os.chdir('SMF2016/without-metro/5-features/')

# X_train = pd.read_csv('geo-svm-train.csv')
print(f'Model features: {len(model.feature_importances_)}')
print(f'Test features: {X_test.shape}')

# print(f"XGBClassifier version: {xgb.__version__}")
# print(f"Shap version: {shap.__version__}")
# print(f"Model's number of features: {len(model.feature_importances_)}")
#input(f"Number of features in test set: {len(X_test.columns)}")

# os.chdir(path)
# dest_repo = 'feature-analysis'
# if not os.path.exists(dest_repo):
#   os.mkdir(dest_repo)
# os.chdir(dest_repo)

start = time.time()
print('\nComputing shap values...')
# print('\nComputing fasttreeshap values...')
explainer = shap.TreeExplainer(model)
# explainer = fasttreeshap.TreeExplainer(model, algorithm='auto' ,n_jobs=-1)
# explainer = shap.KernelExplainer(model.predict_proba, X_train) # for SVC
print(f'\nExplaining hold-out set...')
shap_values =  explainer.shap_values(X_test) # explainer.shap_values(xgb.DMatrix(X_test)) 
# shap_values = explainer(X_test).values  # fasttreeshap
print('shap values computed')
end = time.time()
print(f'Time taken: {end - start} sec')
print('shap values computed')

destination = 'shap-values'
# if not os.path.exists(destination):
#     os.mkdir(destination)
# os.chdir(destination)

np.save('no-metro-shap_values.npy', shap_values)
print("shaply values saved.")

# with open('shap_values.h5', 'wb') as file:
# 	joblib.dump(shap_values, file)

print('Done..!')
# num_classes =  5
# average_shap_values = []

# for class_label in range(num_classes):
# 	class_indices = np.where(Y_test == class_label)[0]
# 	class_shap_values = shap_values[class_indices]
# 	average_shap_values.append(np.mean(class_shap_values, axis=0))

