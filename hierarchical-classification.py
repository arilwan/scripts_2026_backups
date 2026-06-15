## Source: https://github.com/globality-corp/sklearn-hierarchical-classification
## Question: https://stackoverflow.com/q/78358516/17487457
#import graphviz, itertools
import os, joblib, itertools
import time, random
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from imblearn.metrics import geometric_mean_score
from sklearn.linear_model import LogisticRegression
from scipy.cluster import hierarchy
from scipy.fft import fft
import helpers as hp
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt

from sklearn_hierarchical_classification.classifier import HierarchicalClassifier
from sklearn_hierarchical_classification.constants import ROOT
from sklearn_hierarchical_classification.metrics import h_fbeta_score, h_precision_score
from sklearn_hierarchical_classification.metrics import h_recall_score, multi_labeled

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

# sns.set()
plt.rcParams.update({'font.size': 18})
np.random.seed(7)
random.seed(7)

class XGBHierarchicalClassifier(BaseEstimator):
    def __init__(self, **kwargs):
        self.clf = XGBClassifier(**kwargs)
        self.label_map = {}
        self.inverse_label_map = {}
        self.label_counter = 0

    def fit(self, X, y):
        # Map string labels to numeric values
        unique_labels = np.unique(y)
        for label in unique_labels:
            if label not in self.label_map:
                self.label_map[label] = self.label_counter
                self.inverse_label_map[self.label_counter] = label
                self.label_counter += 1
        
        y_numeric = np.array([self.label_map[label] for label in y])

        self.clf.fit(X, y_numeric)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.array([self.inverse_label_map[label] for label in np.argmax(self.predict_proba(X), axis=1)])

    def predict_proba(self, X):
        return self.clf.predict_proba(X)

#  -- load data
filepath = 'data/SMF2016.pkl'
geolife_filepath = "data/Combined_Trips_Instances_With-trip-ID.pkl"

start_time = time.time()

with open(geolife_filepath, 'rb') as file:
    X_train, X_test,Y_train, Y_test = joblib.load(file)

input(f'Given input shape: {X_train.shape}')
# feature subsets
X_train = X_train[..., :4] #[0,1,2,3]] # 4- >gps-acc, 5-> stay_time
X_test  = X_test[..., :4] #[0,1,2,3]]
# 1 class less
#train_mask, test_mask = Y_train != 3, Y_test != 3
#X_train = X_train[train_mask]
#Y_train = Y_train[train_mask]
#X_test = X_test[test_mask]
#Y_test = Y_test[test_mask]
# -- number of classes
if isinstance(Y_train, pd.Series):
    LABELS = list(Y_train.unique())
else:
    LABELS= list(set(np.ndarray.flatten(Y_train)))

# NoClass = len(LABELS)
label_names = ['foot', 'bike', 'bus', 'car', 'metro']
labels = LABELS

# -- compute fft
x_train_fft, train_idx = hp.top_n_fft_components(X_train, 10)
x_test_fft,  test_idx  = hp.top_n_fft_components(X_test, 10) 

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

# -- top FFT components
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

# clf = DecisionTreeClassifier(random_state=0)
#clf = RandomForestClassifier(n_estimators=5000, verbose=1, n_jobs=-1)
clf = XGBClassifier(n_estimators=1000)
# clf = XGBHierarchicalClassifier(n_estimators=1000)
# clf = LogisticRegression(max_iter=5000)
# clf = SVC(kernel='rbf', cache_size= 1_024, # gamma=0.1, C=1, ,
#           decision_function_shape='ovo',probability=True)

path = 'Geolife'
destination = 'hierarchical'

os.chdir(path)
if not os.path.exists(destination):
    os.mkdir(destination)
os.chdir(destination)

# flat model
print('Fitting flat classifier model...')
clf.fit(X_train, Y_train)
flt_pred = clf.predict(X_test)
flt_cm = confusion_matrix(Y_test, flt_pred)

# hierarchical classifier fit
class_hierarchy = {
        ROOT: ["1", "c1"],
        "c1": ["c3", "c2"],
        "c2": ["2", "3"],
        "c3": ["0", "4"],
    }

model = HierarchicalClassifier(
        base_estimator=clf,
        class_hierarchy=class_hierarchy,
    )

# cast the targets to strings so we have consistent typing of labels across hierarchy
# y = y.astype(str)
Y_train = Y_train.astype(str)
Y_test  = Y_test.astype(str)

print("Hierarchical classifier training...")
model.fit(X_train, Y_train)
y_pred = model.predict(X_test)

# report
target_names = ["Class:{}".format(i) for i in range(NoClass)]
report = classification_report(Y_test, y_pred, labels=labels)
ConfusionM = confusion_matrix(Y_test, y_pred, )#labels=labels)

print(f"classification_report:\n {report}")

print(f"Hierarchical evaluation...")
with multi_labeled(Y_test, y_pred, model.graph_) as (Y_test_, y_pred_, graph_):
    h_precision = h_precision_score(Y_test_,y_pred_,graph_)
    h_recall = h_recall_score(Y_test_,y_pred_,graph_)
    h_fbeta = h_fbeta_score(Y_test_,y_pred_,graph_)

predictions = pd.DataFrame({ 'true_label': Y_test, 'prediction':y_pred})
predictions = predictions.astype(int)
predictions.to_csv('predictions.csv', index=False)

end_time = time.time()
duration = end_time - start_time
print(f'Duration:  {1000 * duration} ms')


f = open(f"results.txt", "w")
f.write("Flat classification confusion matrix:")
f.write(f"{str(flt_cm)}")
f.write("\nHierarchical classification:")
f.write(f"\nhRecall: \t {h_recall}")
f.write(f'\nhPrecision: \t {h_precision}')
f.write(f"\nhf1_score: \t {h_fbeta}")
f.write(f"\nDuration: \t {duration}")
f.write('\nConfusion Matrix: \t')
f.write('\n')
f.write(str(ConfusionM))
f.write('\n')
f.write("\nClassification Report: ")
f.write("\n")
f.write(report)
f.close()
