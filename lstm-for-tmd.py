import time, random, optuna
import os, joblib, json
import numpy as np 
import pandas as pd
import helpers as hp 
from keras.models import Sequential
from keras.layers import Dense, Dropout, LSTM, Input
from keras.utils import to_categorical
from imblearn.metrics import geometric_mean_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from keras.metrics import AUC #tf.keras.metrics.
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
from tensorflow.keras.regularizers import l2
import seaborn as sns
import matplotlib.pyplot as plt

np.random.seed(7)
random.seed(7)
tf.random.set_seed(1)

def normalise_data(xtrain, xtest):
	# 1. Flatten to 2Dn_samples, n_steps, n_feat = xtrain.shape
	n_samples, n_steps, n_feat = xtrain.shape
	xtrain_reshaped = xtrain.reshape(-1, n_feat)
	xtest_reshaped  = xtest.reshape(-1, n_feat)
	# 2. Scale
	scaler = StandardScaler()
	xtrain_scaled = scaler.fit_transform(xtrain_reshaped)
	xtest_scaled = scaler.transform(xtest_reshaped) # Use 'transform', NOT 'fit_transform'
	# 3. Reshape back to 3D
	xtrain_normalised = xtrain_scaled.reshape(n_samples, n_steps, n_feat)
	xtest_normalised  = xtest_scaled.reshape(xtest.shape[0], n_steps, n_feat)
	
	return xtrain_normalised, xtest_normalised

def load_dataset(filepath):
	with open(filepath, 'rb') as file:
		xtrain, xtest, ytrain, ytest = joblib.load(file)
		# Keep only first 4 features
	xtrain = xtrain[..., :4]
	xtest = xtest[..., :4]
	# Safer: Removes only the dimension at index 1
	xtrain = xtrain.squeeze(axis=1)
	xtest  = xtest.squeeze(axis=1)
	# eliminate metro class
	# ----- TRAIN -----
	mask_train = ytrain != 4
	xtrain = xtrain[mask_train]
	ytrain = ytrain[mask_train]
	# ----- TEST -----
	mask_test = ytest != 4
	xtest = xtest[mask_test]
	ytest = ytest[mask_test]
	# Normalise input data
	xtrain, xtest = normalise_data(xtrain, xtest)
	print(f'Unique clsses: {np.unique(ytrain)}')
	# print(f'Testset clsses: {np.unique(ytest)}')
	# input(xtest.shape)
	print('Dataset loaded successfullly..!')

	return xtrain, xtest, ytrain, ytest

def build_model(xtrain, xtest, ytrain, ytest, batch_size=64, num_epochs=15):
	# fit model and evaluate
	b_size, n_epochs = batch_size, num_epochs
	n_timesteps, n_features = xtrain.shape[1], xtrain.shape[2] #xtrain.shape[1]
	n_outputs = len(np.unique(ytrain))
	ytrain = to_categorical(ytrain, num_classes=n_outputs)
	ytest = to_categorical(ytest, num_classes=n_outputs)
	model = Sequential()
	# Input layer: (Time-steps, features)
	model.add(Input(shape=(n_timesteps, n_features)))
	# We return sequences, to stack another LSTM deeper logic.
	model.add(LSTM(64, return_sequences=False,))
	model.add(Dropout(0.5)) # dropout - to prevent overfitting
	# Second LSTM layer: return_sequences=False
	# model.add(LSTM(32, return_sequences=False))
	# model.add(Dropout(0.5))
	model.add(Dense(32, activation='relu'))
	model.add(Dense(n_outputs, activation='softmax'))
	#compile
	model.compile(loss='categorical_crossentropy', optimizer='adam',metrics=[AUC(name='auc')])
	# model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy', tf.keras.metrics.AUC(name='auc', multi_label=False)] )
	#fit
	history = model.fit(xtrain, ytrain, epochs=n_epochs, batch_size=b_size, validation_split=0.2, shuffle=False,  verbose=1) # validation_split=0.1,validation_data=(xtest, ytest),

	return history, model

def run_full_evaluation(xtrain, xtest, ytrain, ytest, labels, n_repeats=5):
    # Data structures to store metrics per repeat
    metrics = {
        'precision': [], 'recall': [], 'f1': [], 'auc': []
    }
    n_classes = len(labels)
    total_cm = np.zeros((n_classes, n_classes))

    for i in range(n_repeats):
        print(f"--- Starting Experiment Repeat {i+1} ---")
        
        # 1. Train model (using your build_model function)
        history, model = build_model(xtrain, xtest, ytrain, ytest, num_epochs=5)
        
        # 2. Get predictions
        y_probs = model.predict(xtest)
        y_pred = np.argmax(y_probs, axis=1)
        
        # 3. Compute Metrics (Weighted-averaged for imbalance)
        # precision, recall, f1, _ = precision_recall_fscore_support(
        #     ytest, y_pred, average='weighted'
        # )
        precision = precision_score(ytest, y_pred, average='weighted')
        recall = recall_score(ytest, y_pred, average='weighted')
        f1 = f1_score(ytest, y_pred, average='weighted')

        auc = roc_auc_score(ytest, y_probs, multi_class='ovr', average='weighted')
        
        # 4. Store results
        metrics['precision'].append(precision)
        metrics['recall'].append(recall)
        metrics['f1'].append(f1)
        metrics['auc'].append(auc)
        
        # 5. Accumulate Confusion Matrix
        total_cm += confusion_matrix(ytest, y_pred, labels=range(n_classes))

    # --- FINAL COMPUTATION ---
    summary = {
        'mean': {k: np.mean(v) for k, v in metrics.items()},
        'std': {k: np.std(v) for k, v in metrics.items()},
        'avg_cm': total_cm / n_repeats
    }
    
    return summary, metrics

def plot_custom_cm(avg_cm, labels):
    # Normalise by row (True labels) to get percentages
    cm_perc = avg_cm.astype('float') / avg_cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_perc, annot=True, fmt='.2%', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    
    plt.title('Average Confusion Matrix (Normalized)')
    plt.ylabel('True Mode')
    plt.xlabel('Predicted Mode')
    plt.tight_layout()
    plt.savefig('conf_mat_hm', bbox_inches='tight')

def save_report(filename, metrics):
    with open(filename, "w") as f:
        f.write("\n")
        f.write(f"\nAccuracy:\t\t{metrics['accuracy']}")
        f.write(f"\nRecall:\t\t\t{metrics['recall']}")
        f.write(f"\nPrecision:\t\t{metrics['precision']}")
        f.write(f"\nF1-score:\t\t{metrics['f1_score']}")
        f.write(f"\nROC AUC score:\t\t{metrics['roc_auc']}")
        f.write(f"\nG-Mean:\t\t\t{metrics['gmean']}")

        f.write("\n\nConfusion Matrix:\n")
        f.write(str(metrics['confusion_matrix']))

        f.write("\n\nClassification Report:\n")
        f.write(metrics['classification_report'])
        f.write("\n")

def save_results(results_file, summary, raw_results):
	with open(results_file, 'wb') as file:
		joblib.dump([summary, raw_results], file)
	print(f'Results saved to: {results_file}')

def objective(trial):

    print(f"\n=== Starting Optuna trial {trial.number + 1} ===")
    # ========================
    # SEARCH SPACE
    # ========================
    # Architecture choice
    arch = trial.suggest_categorical("architecture", ["shallow", "deep"])

    # LSTM units
    lstm_units1 = trial.suggest_int("lstm_units1", 32, 128, step=16)

    # Only used in deep model
    if arch == "deep":
        lstm_units2 = trial.suggest_int("lstm_units2", 16, 96, step=16)

    # Dense units
    dense1_units = trial.suggest_int("dense1", 16, 128, step=16)

    if arch == "deep":
        dense2_units = trial.suggest_int("dense2", 16, 128, step=16)

    # Dropout
    dropout1 = trial.suggest_float("dropout1", 0.0, 0.8)

    if arch == "deep":
        dropout2 = trial.suggest_float("dropout2", 0.0, 0.8)

    # Training params
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

    # ========================
    # DATA PREP
    # ========================
    n_timesteps, n_features = Xtrain.shape[1], Xtrain.shape[2]
    n_outputs = len(np.unique(ytrain))

    ytr = to_categorical(ytrain, num_classes=n_outputs)

    # ========================
    # BUILD MODEL
    # ========================
    model = Sequential()
    model.add(Input(shape=(n_timesteps, n_features)))

    # -------- SHALLOW --------
    if arch == "shallow":
        model.add(LSTM(lstm_units1))
        model.add(Dropout(dropout1))
        model.add(Dense(dense1_units, activation="relu"))

    # -------- DEEP --------
    else:
        model.add(LSTM(lstm_units1, return_sequences=True))
        model.add(Dropout(dropout1))
        model.add(Dense(dense1_units, activation="relu"))
        model.add(LSTM(lstm_units2))
        model.add(Dropout(dropout2))
        model.add(Dense(dense2_units, activation="relu"))

    # Output layer
    model.add(Dense(n_outputs, activation="softmax"))

    # ========================
    # COMPILE
    # ========================
    opt = Adam(learning_rate=lr)
    model.compile(loss="categorical_crossentropy", optimizer=opt, metrics=[AUC(name="auc")])

    # ========================
    # TRAIN
    # ========================
    history = model.fit(
        Xtrain, ytr,
        validation_split=0.2,
        epochs=20,      # keep small for search
        batch_size=batch_size,
        shuffle=False,
        verbose=1
    )

    val_auc = max(history.history["val_auc"])
    return val_auc

def save_best_trial(
    study,
    filepath="best_trial.json",
    recreate_study=False,
    storage="sqlite:///optuna.db",
    study_name="lstm_study",
    direction="maximize"):
    
    result = {
        "best_value": study.best_trial.value,
        "best_params": study.best_trial.params
    }

    with open(filepath, "w") as f:
        json.dump(result, f, indent=4)

    print(f"Best trial saved to {filepath}")

    # Optional persistent study creation/loading
    if recreate_study:
        study = optuna.create_study(
            direction=direction,
            storage=storage,
            study_name=study_name,
            load_if_exists=True
        )
        print("Persistent study created/loaded.")
    
    return study
	
smf2016 = 'data/features-instances.pkl'
geolife = 'data/combined-geo.pkl'

Xtrain, Xtest, ytrain, ytest = load_dataset(smf2016)

# history, lstm_model = build_model(Xtrain, Xtest, ytrain, ytest, 64, 100)

# After calling build_model and getting 'history'
# history_dict = history.history

# with open('training_history.json', 'w') as f:
#     json.dump(history_dict, f)

# # Calculating the test accuracy, precision, recall
# pred_proba = lstm_model.predict(Xtest)
# ypred = np.argmax(pred_proba, axis=1)

# predictions = pd.DataFrame({'true_label': ytest, 'prediction':ypred})
# predictions = predictions.astype(int)
# predictions.to_csv('predictions.csv', index=False)

# # metrics evaluation
# LABELS = list(np.unique(ytrain)) #[0,1,2,3]
# NoClass = len(LABELS)

# accuracy = accuracy_score(ytest, ypred)
# f1 = f1_score(ytest, ypred, average='weighted')
# recall = recall_score(ytest, ypred, average='weighted')
# precision = precision_score(ytest, ypred, average='weighted')
# gmean = geometric_mean_score(ytest, ypred, average='weighted', 
# 	  correction=0.001)
# roc = roc_auc_score(ytest, pred_proba, average='weighted', 
#     multi_class='ovr',labels=LABELS)

# label_names = ['foot', 'bike', 'bus', 'car',] # 'metro']

# print('Classification report')
# target_names = ["Class:{}".format(i) for i in range(NoClass)]
# report = classification_report(ytest, ypred, labels=LABELS)
# print(report)

# ConfusionM = confusion_matrix(ytest, ypred, labels=LABELS)

# metrics = {
#     "accuracy": accuracy,
#     "recall": recall,
#     "precision": precision,
#     "f1_score": f1,
#     "roc_auc": roc,
#     "gmean": gmean,
#     "confusion_matrix": ConfusionM,
#     "classification_report": report
# }

# save_report("report.txt", metrics)

# change to destination repo
destination_dir = 'lstm/SMF2016/n_repeats-2'
os.chdir(destination_dir)

# N repeart usage
# labels = ['Foot', 'Bike', 'Bus', 'Car',]# 'Metro']
label_names = ['foot', 'bike', 'bus', 'car',] # 'metro']
# results_summary, raw_results = run_full_evaluation(Xtrain, Xtest, ytrain, ytest, 
# 	label_names, n_repeats=10)
# plot_custom_cm(results_summary['avg_cm'], label_names)

# final_results = 'results.joblib'
# save_results(final_results, results_summary, raw_results)

study = optuna.create_study(
    direction="maximize",
    storage="sqlite:///optuna.db",
    study_name="lstm_study",
    load_if_exists=True
)

study.optimize(objective, n_trials=10)

save_best_trial(study)
print("Best trial:")
print(study.best_trial.params)
print(study.best_trial.value)
