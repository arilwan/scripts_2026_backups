## Source: https://github.com/globality-corp/sklearn-hierarchical-classification
## Question: https://stackoverflow.com/q/78358516/17487457
import graphviz, itertools
import os, joblib
import time, random
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import confusion_matrix
from sklearn.linear_model import LogisticRegression
from scipy.cluster import hierarchy
from scipy.fft import fft
import helpers as hp
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

# sns.set()
plt.rcParams.update({'font.size': 18})
np.random.seed(7)
random.seed(7)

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

def smilarity_matrix(confusion_matrix):
	# Normalize confusion matrix
	row_sums = confusion_matrix.sum(axis=1)
	normalized_matrix = confusion_matrix / row_sums[:, np.newaxis]

	# Compute overlap matrix
	n_classes = len(confusion_matrix)
	overlap_matrix = np.zeros((n_classes, n_classes))
	for i in range(n_classes):
		for j in range(n_classes):
			if i != j:
				overlap_matrix[i, j] = (normalized_matrix[i, j] + normalized_matrix[j, i]) / 2
			else:
				overlap_matrix[i, j] = 1

	return 1 - overlap_matrix

def render_tree(tree, labels):
    dot = graphviz.Digraph('cluster_hierarchy')
    render_tree_recursive(tree, dot, labels)
    return dot

def render_tree_recursive(node, dot, labels, parent=None, counter=[1]):
    label = None
    if node.count == 1 and node.id < len(labels):
        label = labels[node.id]
    elif parent is None:
        label = "Root"
    else:
        label = f"c{counter[0]}"
        counter[0] += 1

    dot.node(f"c{node.id}", label)
    if parent is not None:
        dot.edge(f"c{parent.id}", f"c{node.id}")
    if node.left is not None:
        render_tree_recursive(node.left, dot, labels, node, counter)
    if node.right is not None:
        render_tree_recursive(node.right, dot, labels, node, counter)

def plot_dendrogram(class_hierarchy, labels):
	# figure
	fig, ax = plt.subplots()
	hierarchy.dendrogram(class_hierarchy, labels=labels, ax=ax, distance_sort='descending')
	plt.savefig('dendrog.png')

os.chdir('some-testing')

filepath1 = 'pendigits.tra'
filepath2 = "pendigits.tes"

features = []
for i in range(16):
    feature = f'Attribute{i+1}'
    features.append(feature)

features.append('y')

start_time = time.time()

X_train = pd.read_csv(filepath1, names=features,)
X_test  = pd.read_csv(filepath2, names=features)
Y_train = X_train.pop('y')
Y_test  = X_test.pop('y')


labels = ['foot', 'bike', 'bus', 'car', 'metro']
label_names = ['Class-'+str(i+1) for i in range(10)]

# fit classifier, evaluate conf_matrix
alg = 'RF'
classifier = RandomForestClassifier(n_estimators=1000)
# classifier = SVC(kernel='linear', cache_size= 1_200, # gamma=0.1, C=1, 
#           decision_function_shape='ovo',)#probability=True)
classifier.fit(X_train, Y_train)

y_pred = classifier.predict(X_test)

conf_matrix = confusion_matrix(Y_test, y_pred, )

# change dir
if not os.path.exists(alg):
    os.mkdir(alg)
os.chdir(alg)

# tree hierarchy
similarity_distance = smilarity_matrix(conf_matrix)
hc = hierarchy.linkage(similarity_distance, method='complete')
class_hierarchy = hierarchy.to_tree(hc)

graph = render_tree(class_hierarchy, labels=label_names)
graph.format = 'png'  # Set the format (e.g., 'png', 'pdf', 'svg', etc.)
graph.render('hierarchical_tree', view=True)  # Save the figure with the specified filename

plot_dendrogram(class_hierarchy, labels=label_names)