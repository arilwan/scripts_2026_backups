import time, os, json
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense, Flatten, Dropout, LSTM
from keras.utils import to_categorical
from keras.metrics import AUC

def load_file(filepath):
	#"load a single file as np array"
	dataframe = pd.read_csv(filepath, header=None, delim_whitespace=True)
	return dataframe.values

def load_group(filenames, prefix=''):
	#"load list of files and return as 3d np array"
	loaded = list()
	for name in filenames:
		data = load_file(prefix + name)
		loaded.append(data)
	#stack group, so features are in 3rd dim
	loaded = np.dstack(loaded)
	return loaded

def load_dataset_group(group, prefix=''):
	#load a dataset group (train/test)
	filepath = prefix + group + '/Inertial Signals/'
	#load all 9 files as a signle array
	filenames = list()
	#total acceleration
	filenames += ['total_acc_x_'+group+'.txt', 'total_acc_y_'+group+'.txt', 'total_acc_z_'+group+'.txt']
	# body acceleration
	filenames += ['body_acc_x_'+group+'.txt', 'body_acc_y_'+group+'.txt', 'total_acc_z_'+group+'.txt']
	# body gyroscope
	filenames += ['body_gyro_x_'+group+'.txt', 'body_gyro_y_'+group+'.txt', 'body_gyro_z_'+group+'.txt']
	# load input data
	X = load_group(filenames, filepath)
	# load class output
	y = load_file (prefix + group + '/y_'+group+'.txt')
	return X, y


def load_dataset(prefix=''):
	# load the dataset, returns train & test X and y elements
	# load all train
	trainX, trainy = load_dataset_group('train', prefix + 'data/HARDataset/')
	print(f'Train input shape: {trainX.shape}, \t Train label shape: {trainy.shape}')
	# load all test
	testX, testy = load_dataset_group('test', prefix + 'data/HARDataset/')
	print(f'Test input shape: {testX.shape}, \t Test label shape: {testy.shape}')
	# zero-offset class values
	trainy = trainy - 1
	testy = testy - 1
	# one hot encode y
	trainy = to_categorical(trainy)
	testy = to_categorical(testy)
	print('=' * 70)
	print("Dataset loaded successfully!")
	print('=' * 70)
	print(f'Train input: {trainX.shape}, Train label: {trainy.shape}, \
	   Test input: {testX.shape}, Test label: {testy.shape}')
	print('')
	return trainX, trainy, testX, testy

def evaluate_model(trainX, trainy, testX, testy):
	# fit and evaluate model
	verbose, epochs, batch_size = 1, 15, 64
	n_timesteps, n_features, n_outputs = trainX.shape[1], trainX.shape[2], trainy.shape[1]
	model = Sequential()
	model.add(LSTM(100, input_shape=(n_timesteps, n_features)))
	model.add(Dropout(0.5))
	model.add(Dense(100, activation='relu'))
	model.add(Dense(n_outputs, activation='softmax'))
	model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
	# fit model
	model.fit(trainX, trainy, epochs=epochs, batch_size=batch_size, verbose=verbose)
	# evaluate
	_, acuracy = model.evaluate(testX, testy, batch_size=batch_size, verbose=verbose)
	return acuracy

def build_model(trainX, trainy, testX, testy, batch_size=64, num_epochs=10):
	# fit and evaluate model
	verbose, epochs, batch_size = 1, 15, 64
	n_timesteps, n_features, n_outputs = trainX.shape[1], trainX.shape[2], trainy.shape[1]
	model = Sequential()
	model.add(LSTM(100, input_shape=(n_timesteps, n_features)))
	model.add(Dropout(0.5))
	model.add(Dense(100, activation='relu'))
	model.add(Dense(n_outputs, activation='softmax'))
	model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=[AUC(name='auc', multi_label=True)]) # metrics=[AUC(name='auc', multi_label=True)]
	# fit model
	history = model.fit(trainX, trainy, epochs=num_epochs, batch_size=batch_size, validation_split=0.2, verbose=1)
	
	return history, model

def summarise_results(scores):
	# summarise scores
	print(scores)
	m, s = np.mean(scores), np.std(scores)
	print(f'Accuracy: {m:.3f}% (+/-{s:.3f})') #print('Accuracy: %.3f%% (+/-%.3f)' % (m, s))

def run_experiment(repeats=10):
	start_time = time.time()
	# load data
	trainX, trainy, testX, testy = load_dataset()
	# repeat exp
	scores = []
	for r in range(repeats):
		run_start = time.time()
		score = evaluate_model(trainX, trainy, testX, testy)
		score = score * 100.0
		elapsed = time.time() - run_start
		print(f'>#{r+1}: {score:.3f} \t Time: {elapsed:.2f} seconds') # print('>#%d: %.3f' % (r+1, score))
		scores.append(score)
	# summarise results
	summarise_results(scores)

	total_time = time.time() - start_time
	print('=' * 70)
	print(f'Total runtime: {total_time: .2f} seconds.')
	print('=' * 70)

# run experiment
# run_experiment(3)

# my testing
# load dataset
trainX, trainy, testX, testy = load_dataset()

# ===== SETTINGS  === 
destination_dir = 'har'
os.chdir(destination_dir)

# fit model, 100 epochs, metric -acc
history, model = build_model(trainX, trainy, testX, testy, 32, 100)

# After calling build_model and getting 'history'
history_dict = history.history

with open('training_history.json', 'w') as f:
    json.dump(history_dict, f)