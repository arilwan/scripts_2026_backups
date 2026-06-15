## Source: https://github.com/globality-corp/sklearn-hierarchical-classification
## Question: https://stackoverflow.com/q/78358516/17487457
##import graphviz, itertools
import os, joblib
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
filepath1 = 'some-testing/pendigits.tra'
filepath2 = "some-testing/pendigits.tes"

features = []
for i in range(16):
    feature = f'Attribute{i+1}'
    features.append(feature)

features.append('y')
# labels = [x for x in range(len(features[:-1]))]#[0,1,2,3,4]
# input(labels)

start_time = time.time()

X_train = pd.read_csv(filepath1, names=features,)
X_test  = pd.read_csv(filepath2, names=features)
Y_train = X_train.pop('y')
Y_test  = X_test.pop('y')

label_names = ['Class_'+str(i+1) for i in range(10)]
labels = [x for x in range(len(label_names))]
NoClass = len(labels)


alg = 'RF'
# clf = DecisionTreeClassifier(random_state=0)
clf = RandomForestClassifier(n_estimators=500, verbose=1, n_jobs=-1)
# clf = XGBClassifier(n_estimators=1000)
# clf = XGBHierarchicalClassifier(n_estimators=1000)
# clf = LogisticRegression(max_iter=5000)
# clf = SVC(kernel='rbf', cache_size= 1_024, # gamma=0.1, C=1, ,
#           decision_function_shape='ovo',probability=True)

os.chdir('some-testing')

if not os.path.exists(alg):
    os.mkdir(alg)
os.chdir(alg)

# flat model
print('Fitting flat classifier model...')
clf.fit(X_train, Y_train)
flt_pred = clf.predict(X_test)
flt_cm = confusion_matrix(Y_test, flt_pred)
flt_pre = precision_score(Y_test, flt_pred, average='weighted')
flt_rec = recall_score(Y_test, flt_pred, average='weighted')
flt_f1  = f1_score(Y_test, flt_pred, average='weighted')

# hierarchical classifier fit
class_hierarchy = {
        ROOT: ["c1", "c3"],
        "c1": ["7", "c2"],
        "c3": ["c4", "c6"],
        "c2": ["1", "2"],
        "c4": ["3", "c5"],
        "c6": ["c7", "c8"],
        "c5": ["5", "9"],
        "c7": ["0", "8"],
        "c8": ["4", "6"]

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
f.write('\n')
f.write(f"{str(flt_cm)}")
f.write('\n')
f.write(f"\nFlat clf recall: \t {flt_rec}")
f.write(f"\nFlat clf precision: \t {flt_pre}")
f.write(f"\nFlat clf f1_score: \t {flt_f1}")
f.write("\nHierarchical classification:")
f.write('\nConfusion Matrix: \t')
f.write('\n')
f.write(str(ConfusionM))
f.write('\n')
f.write(f"\nhRecall: \t {h_recall}")
f.write(f'\nhPrecision: \t {h_precision}')
f.write(f"\nhf1_score: \t {h_fbeta}")
f.write(f"\nDuration: \t {duration}")
f.write("\nClassification Report: ")
f.write("\n")
f.write(report)
f.close()