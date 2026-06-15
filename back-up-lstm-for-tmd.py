import time, random
import os, joblib, json
import numpy as np 
import pandas as pd
import helpers as hp 
from keras.models import Sequential
from keras.layers import Dense, Flatten, Dropout, LSTM
from keras.utils import to_categorical
from imblearn.metrics import geometric_mean_score
import matplotlib.pyplot as plt
from matplotlib import gridspec
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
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
	print(f'Unique clsses: {np.unique(ytrain)}')
	print('Dataset loaded successfullly..!')

	return xtrain, xtest, ytrain, ytest

def build_model(xtrain, xtest, ytrain, ytest, batch_size=64, num_epochs=15):
	# fit model and evaluate
	b_size, n_epochs = batch_size, num_epochs
	n_timesteps, n_features = xtrain.shape[1], xtrain.shape[2]
	n_outputs = len(np.unique(ytrain))
	ytrain = to_categorical(ytrain, num_classes=n_outputs)
	#ytest = to_categorical(ytest, num_classes=n_outputs)
	model = Sequential()
	model.add(LSTM(16, input_shape=(n_timesteps, n_features),
		recurrent_dropout=0.2,
    #    kernel_regularizer=l2(0.01)
        ))
	# model.add(Dropout(0.5))
	model.add(Dense(32, activation='relu'))
	model.add(Dense(n_outputs, activation='softmax'))
	#compile
	model.compile(loss='categorical_crossentropy', optimizer='adam',metrics=[AUC(name='auc', multi_label=True)])
	# model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy', tf.keras.metrics.AUC(name='auc', multi_label=True)] )
	#fit
	history = model.fit(xtrain, ytrain, epochs=n_epochs, batch_size=b_size, shuffle=False, validation_split=0.2, verbose=1) # validation_data=(xtrain, ytrain)

	return history, model
	
smf2016 = 'data/features-instances.pkl'
geolife = 'data/combined-geo.pkl'
destination_dir = 'lstm/16'

Xtrain, Xtest, ytrain, ytest = load_dataset(smf2016)

history, lstm_model = build_model(Xtrain, Xtest, ytrain, ytest, 64, 100)

# After calling build_model and getting 'history'
history_dict = history.history

# Save to a file
os.chdir(destination_dir)
with open('training_history.json', 'w') as f:
    json.dump(history_dict, f)

# Calculating the test accuracy, precision, recall
pred_proba = lstm_model.predict(Xtest)
ypred = np.argmax(pred_proba, axis=1)

# print(pred_proba)
