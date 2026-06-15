import os, time 
import numpy as np
import pandas as pd 
import joblib, random
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import matthews_corrcoef
from sklearn.metrics import cohen_kappa_score
from imblearn.metrics import geometric_mean_score
import helpers as hp
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.fft import fft, fftfreq, fftshift
import itertools
from collections import Counter
from imblearn.over_sampling import SMOTE
from sklearn.inspection import permutation_importance

sns.set()
plt.rcParams.update({'font.size': 18})
np.random.seed(7)
random.seed(7)

filepath1 = 'SMF2016-dataset/data-backup/processed-data/trainset_ids.csv'  
filepath2 = 'SMF2016-dataset/data-backup/processed-data/testset_ids.csv'  
train_ids = pd.read_csv(filepath1)
test_ids = pd.read_csv(filepath2)
filepath = 'SMF2016-dataset/data-backup/processed-data/features-instances.pkl'
# geolife_filepath = "../Geolife/Set-1/Combined_KerasData_Instances.pkl" # 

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

x_train_fft = top_n_fft_components(X_train, 10) # fft_transform(X_train)
x_test_fft = top_n_fft_components(X_test, 10) # fft_transform(X_test)

X_train = hp.feature_statistics(X_train)
X_test  = hp.feature_statistics(X_test)

# input(f'x_train_fft shape (N): {x_train_fft.shape}')
n_components = x_train_fft.shape[2] 

X_train = np.swapaxes(X_train, 3,2).reshape(X_train.shape[0], -1)
X_test = np.swapaxes(X_test, 3,2).reshape(X_test.shape[0], -1)

# time-domain feature statistics df
attr = ['speed', 'accel', 'jerk', 'b-rate']
stat = ['min', 'max', 'mean', 'std', 'median', 'mad', 'iqr', 'p25', 'p75', 'p85']
time_domain_feat_stat = ["_".join(i) for i in itertools.product(attr, stat)]

# X_train = pd.DataFrame(X_train, columns=time_domain_feat_stat)
# X_test = pd.DataFrame(X_test, columns=time_domain_feat_stat)
input(f'X_train shape: {X_train.shape}')

# x_train_fft = hp.feature_statistics(x_train_fft)
# x_test_fft  = hp.feature_statistics(x_test_fft)

n_freq_features = [i +1 for i in range(n_components)]
n_freq_features = [str(i) for i in n_freq_features] 

# top FFT components
freq_features = ['speed_fft', 'accel_fft', 'jerk_fft', 'b-rate_fft']
top_n = list()
for n in range(n_components):
    i = f'top_{n+1}'
    top_n.append(i)

freq_features = ["_".join(i) for i in itertools.product(freq_features, top_n)]

x_train_fft = np.swapaxes(x_train_fft, 3,2).reshape(x_train_fft.shape[0], -1)
x_test_fft = np.swapaxes(x_test_fft, 3,2).reshape(x_test_fft.shape[0], -1)

# x_train_fft = pd.DataFrame(x_train_fft, columns=freq_features)
# x_test_fft  = pd.DataFrame(x_test_fft, columns=freq_features)
input(f'x_train_fft shape: {x_train_fft.shape}')

# trip_id = test_ids.pop('trip-id')
# segment_id = test_ids.pop('segment-id')

#  pandas dataframe
# X_train = pd.concat([X_train, x_train_fft], axis=1)
# X_test  = pd.concat([X_test, x_test_fft], axis=1)

# SFFS selected features (via RF)
sffs_features = ('sp_min', 'sp_max', 'sp_std', 'sp_median', 'sp_p25', 
	'sp_p85', 'ac_min', 'ac_max', 'ac_mean', 'ac_std', 'ac_median', 
	'ac_mad', 'jk_min', 'jk_max', 'jk_std', 'jk_p75', 'jk_p85', 
	'br_min', 'br_std', 'br_median', 'br_p85', 'speed_fft_4', 'speed_fft_16',
	'speed_fft_20', 'speed_fft_35', 'speed_fft_38', 'accel_fft_5',
	'accel_fft_18', 'accel_fft_19', 'accel_fft_37', 'accel_fft_40', 
	'accel_fft_44', 'accel_fft_50', 'jerk_fft_15', 'jerk_fft_39', 'jerk_fft_42',
	'jerk_fft_43', 'jerk_fft_46', 'b-rate_fft_1', 'b-rate_fft_2', 'b-rate_fft_15', 
	'b-rate_fft_23', 'b-rate_fft_25', 'b-rate_fft_32', 'b-rate_fft_35', 'b-rate_fft_38', 
	'b-rate_fft_40', 'b-rate_fft_42', 'b-rate_fft_47', 'b-rate_fft_49')

# sffs_features = list(sffs_features)

# X_train = X_train[sffs_features]
# X_test  = X_test[sffs_features]
X_train = np.concatenate((X_train, x_train_fft), axis=1)
X_test = np.concatenate((X_test, x_test_fft), axis=1)
input(f'final input shape: {X_train.shape}')

train_sub = X_train[:70]
test_sub = X_test[:30]

# # print("Invoking SMOTE") # resample data
# print('Original dataset shape %s' % Counter(Y_train))
# smote = SMOTE(sampling_strategy='not majority', n_jobs=-1, random_state=123)
# #oversampler = sv.MulticlassOversampling(sv.MWMOTE())
# X_train, Y_train = smote.fit_resample(X_train, Y_train)
# input('Resampled dataset shape %s' % Counter(Y_train))

alg = 'DT'
os.chdir(f'SMF/DT/ITSC2023') # Geolife/ITSC2023
dest_repo = 'time_n_top_10_FFT' #f"{alg}"
if not os.path.exists(dest_repo):
    os.mkdir(dest_repo)
os.chdir(dest_repo)

start_time = time.time()

# number of classes
if isinstance(Y_train, pd.Series):
	LABELS = list(Y_train.unique())
else:
	LABELS= list(set(np.ndarray.flatten(Y_train)))

NoClass = len(LABELS)

# feature scaling
scaler = MinMaxScaler()

# DataFrame input
X_train = pd.DataFrame(scaler.fit_transform(X_train.values), columns=X_train.columns, index=X_train.index)
X_test = pd.DataFrame(scaler.transform(X_test.values), columns=X_test.columns, index=X_test.index)

model = DecisionTreeClassifier(random_state=0)

print('\nmodel fit...')
model.fit(X_train, Y_train)

# # Step 2: Calculate permutation importances
print("Performing feature importance permutation...")
perm_importance = permutation_importance(model, X_train, Y_train, 
    n_repeats=10, random_state=42, scoring= "roc_auc_ovr")
print("\t...Feature importance permutation.!")
feature_names = X_train.columns  # List of feature names
feature_importance_scores = perm_importance.importances_mean
feature_importance_ranking = np.argsort(feature_importance_scores)[::-1]

with open('permutation-importance-scores.txt', 'w') as fp:
    for score in feature_importance_scores:
        fp.write(f'{score}\n')

with open('feature-names.txt', 'w') as fn:
    for fname in feature_names:
        fn.write(f'{fname}\n')

#model predict
y_pred = model.predict(X_test)
pred_prob = model.predict_proba(X_test)
end_time = time.time()

predictions = pd.DataFrame({ #'trip-id': trip_id, 'segment-id': segment_id,
	'true_label': Y_test, 'prediction':y_pred})
predictions = predictions.astype(int)
predictions.to_csv('predictions.csv', index=False)

test_acc = accuracy_score(Y_test, y_pred)
print('Accuracy test: ' ,test_acc)
print(f'Duration:  {1000 * (end_time - start_time)} ms')

f1 = f1_score(Y_test, y_pred, average='weighted')
recall = recall_score(Y_test, y_pred, average='weighted')
precision = precision_score(Y_test, y_pred, average='weighted')
gmean = geometric_mean_score(Y_test, y_pred, average='weighted', 
	  correction=0.001)
matthews_coef = matthews_corrcoef(Y_test, y_pred)
c_kappa = cohen_kappa_score(Y_test, y_pred)

labels = [0,1,2,3,4]

#save model
filename = 'model.h5'
with open(filename, 'wb') as file:
	joblib.dump(model, file)

roc = roc_auc_score(Y_test, pred_prob, average='weighted', 
    multi_class='ovr',labels=labels)
print(f"ROC score: {roc}")

balanced_accuracy = balanced_accuracy_score(Y_test, y_pred)
print(f"Balanced accuracy: {balanced_accuracy}")

print('classification report')
target_names = ["Class:{}".format(i) for i in range(NoClass)]
report = classification_report(Y_test, y_pred, labels=labels)
print(report)

label_names = ['foot', 'bike', 'bus', 'car', 'metro']
#plot classification report
hp.plot_classification_report(report, file=f'{alg}', 
                              title=f"Classification Report")
#plt.show()

ConfusionM = confusion_matrix(Y_test, y_pred, labels=labels)#labels=label_names)

#fig.subplots_adjust(left=0.0, right=1.0, bottom=1.0, top=1.0)
hp.plot_confusion_matrix(ConfusionM, classes=np.asarray(label_names), normalize=True,
                      file='confusion_matrix_normalized', title=f'Normalized Confusion Matrix')

hp.plot_confusion_matrix(ConfusionM, classes=np.asarray(label_names), normalize=False,
                      file='confusion_matrix', title=f'Confusion Matrix')

hp.plot_confusion_matrix_no_color(ConfusionM, classes=np.asarray(label_names), 
	normalize=False, file='confusion_matrix', title=f'Confusion Matrix')

# get importance
feat_importance = model.feature_importances_
feature_importances = hp.get_feature_importance(feature_names, feat_importance)
hp.plot_feature_importance(feature_importances,n_features=20, title="SMF2016 Feature Importance")

f = open(f"{alg}.txt", "w")
f.write("\n")
f.write(f'\nTest accuracy: \t\t {test_acc}')
f.write(f"\nRecall: \t {recall}")
f.write(f'\nPrecision: \t {precision}')
f.write(f"\nf1_score: \t {f1}")
f.write(f"\nROC AUC score: \t {roc}" )
f.write(f'\nBalanced accuracy: {balanced_accuracy}')
f.write(f'\nG-Mean: {gmean}')
f.write(f'\nmatthews_coef: {matthews_coef}')
f.write(f'\nCohen Kappa: {c_kappa}')
f.write('\nbest parameters: ')
f.write('\nConfusion Matrix: \t')
f.write('\n')
f.write(str(ConfusionM))
f.write('\n')
f.write("\nClassification Report: ")
f.write("\n")
f.write(report)
f.write("\n")
for i, feature_index in enumerate(feature_importance_ranking):
    feature_name = feature_names[feature_index]
    importance_score = feature_importance_scores[feature_index]
    f.write(f'Rank {i+1}: {feature_name} (Importance Score: {importance_score})\n')
f.close()


# segments_summary = (
#     predictions['true_label'].eq(predictions['prediction'])
#       .groupby([predictions['true_label'],predictions['trip-id'], predictions['segment-id']]).mean()
#       .ge(0.5)
#       .groupby(level='true_label').agg(['size','sum'])
#       .rename(columns={'size':'total-segments','sum':'correctly-predicted'})\
#       .assign(recall = lambda x: round(x['correctly-predicted']/x['total-segments'], 2))
#       .reindex(range(5), fill_value='-')
#       .reset_index())

# trips_summary = (
#     predictions['true_label'].eq(predictions['prediction'])
#       .groupby([predictions['true_label'],predictions['trip-id']]).mean()
#       .ge(0.5)
#       .groupby(level='true_label').agg(['size','sum'])
#       .rename(columns={'size':'total-trips','sum':'correctly-predicted'})\
#       .assign(recall = lambda x: round(x['correctly-predicted']/x['total-trips'],2))
#       .reindex(range(5), fill_value='-')
#       .reset_index())

# segments_summary.to_csv('segments_summary.csv', index=False)
# trips_summary.to_csv('trips_summary.csv', index=False)