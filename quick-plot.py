import os, warnings
import pandas as pd
import numpy as np
import helpers as hp
from sklearn.metrics import classification_report, confusion_matrix

warnings.filterwarnings("ignore")

path = 'lstm/geolife'
os.chdir(f'{path}')

predictions = pd.read_csv('predictions.csv')

LABELS = [0, 1, 2, 3, 4]
NoClass = len(LABELS)
label_names = ['foot','bike', 'bus', 'car', 'metro']

report = classification_report(predictions['true_label'], predictions['prediction'], labels=LABELS)

ConfusionM = confusion_matrix(predictions['true_label'], predictions['prediction'], labels=LABELS)

hp.plot_classification_report(report, file='new', title=' ')
hp.plot_confusion_matrix(ConfusionM, classes=np.asarray(label_names), normalize=False,
                      file='new_cm', title=' ')
hp.plot_confusion_matrix(ConfusionM, classes=np.asarray(label_names), normalize=True,
                      file='new_cm_normalized', title=f'Normalized Confusion Matrix')
