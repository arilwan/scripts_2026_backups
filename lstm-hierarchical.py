import time, random
import os, joblib, json
import numpy as np 
import pandas as pd
import helpers as hp 
from keras.models import Sequential
from keras.layers import Dense, Dropout, LSTM, Input, TimeDistributed
from keras.utils import to_categorical
from imblearn.metrics import geometric_mean_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from keras.metrics import AUC #tf.keras.metrics.
import tensorflow as tf
from tensorflow.keras.regularizers import l2

np.random.seed(7)
random.seed(7)
tf.random.set_seed(1)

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
	# xtrain, xtest = normalise_data(xtrain, xtest)
	print('Dataset loaded successfullly..!')

	return xtrain, xtest, ytrain, ytest


def hirarchical_lstm(xtrain, xtest, ytrain, ytest, batch_size=64, num_epochs=15):
	# ----------------------------------
	# Timesteps, batch size, epochs, etc
	# ----------------------------------
	b_size, n_epochs = batch_size, num_epochs
	n_timesteps, n_features = xtrain.shape[1], xtrain.shape[2]
	n_outputs = len(np.unique(ytrain))
	ytrain = to_categorical(ytrain, num_classes=n_outputs)
	ytest = to_categorical(ytest, num_classes=n_outputs)
	# ----------------------------------
	# Window level encoder
	# ----------------------------------
	window_encoder = Sequential()
	window_encoder.add(Input(shape=(n_timesteps, n_features)))
	window_encoder.add(LSTM(units=128, input_shape=(100, 4),
        return_sequences=False))
	# ---------------------------------------
	# Hierarchical trip model
	# ---------------------------------------
	model = Sequential()
	# Input (num_windows, timesteps, features)
	model.add(TimeDistributed(window_encoder,
        input_shape=(None, 10, n_timesteps, n_features)))
	# LSTM over window embeddings
	model.add(LSTM(units=128, return_sequences=False))
	# Output layer
	model.add(Dense(units=4, activation='softmax'))
	# Compile
	model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',
		metrics=['accuracy'])
	# Fit model
	history = model.fit(xtrain, ytrain, epochs=n_epochs, batch_size=b_size, 
	validation_split=0.2, shuffle=False,  verbose=1) # validation_data=(xtest, ytest),

	return history, model

def run_experiment(dataset):
	# load data
	Xtrain, Xtest, ytrain, ytest = load_dataset(smf2016)
	# Train model
	history, lstm_model = hirarchical_lstm(Xtrain, Xtest, ytrain, ytest, 64, num_epochs=10)
	# return model and hsitory
	return history, model

# run experiment
smf2016 = 'data/features-instances.pkl'
geolife = 'data/combined-geo.pkl'
destination_dir = 'lstm/hierarchical'

history, model = run_experiment(smf2016)
# After calling build_model and getting 'history'
history_dict = history.history

# Save to a file
os.chdir(destination_dir)
with open('training_history_p10.json', 'w') as f:
    json.dump(history_dict, f)