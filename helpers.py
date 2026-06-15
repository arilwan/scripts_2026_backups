"""
==============================================================================
Helper functions to compute and plot reports
==============================================================================
"""
import itertools, time 
import numpy as np
import pandas as pd 
import matplotlib
import matplotlib.pyplot as plt
from collections import Counter
from functools import partial
from scipy.stats import iqr
from scipy.fft import fft
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import label_binarize
import matplotlib.colors as mcolors
import seaborn as sns
import shap 
import matplotlib.ticker as tkr
from ast import literal_eval

#font = {'family' : 'normal',
#        'weight' : 'bold',
#        'size'   : 18}

font = {'family' : 'monospace',
        'weight' : 'bold',
        'size'   : 24}

matplotlib.rc('font', **font)
#plt.rcParams.update({'font.size': 18}) 

#class distribution function
def class_distrib(arr):
    title = "Class Distribution"
    width = 64   # total width between the %%% markers
    print('-' * 70)
    print(f"%%%{title.center(width)}%%%")
    print('-' * 70)
    counter = Counter(arr)
    for c, v in sorted(counter.items() , key=lambda x: x[0]):
        per = v / len(arr) * 100
        print('Class = %d,\tCount = %d,\tPercentage = %.2f%%' % (c, v, per))
    print('Press Enter to continue ...')
    #input()
    print('-' * 70)
#    return c, v, per

# calculate accuracy
def cal_accuracy(guess, yTest):
    yTest = [int(i) for i in yTest]
    guess = [int(i) for i in guess]

    if(len(guess) == len(yTest)):
        iquals = sum(1 if x == y else 0 for x, y in zip(guess, yTest))
        acc = iquals/len(yTest)
    else:
        acc = 0
        print("ERROR - guess list not the same size as yTest")

    return acc

# confusion matrix plot func
def plot_confusion_matrix(cm, classes, title,
                          normalize=False,
                          file='confusion_matrix',
                          cmap=plt.cm.Blues):
    """
    This function prints and plots the confusion matrix.
    Normalization can be applied by setting `normalize=True`.
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_title = "Normalized confusion matrix"
    else:
        cm_title = title

    # print(cm)

    plt.figure(figsize=(10,8))
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(cm_title, fontsize=18)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, )#rotation=45,)# fontsize=14)
    plt.yticks(tick_marks, classes, )#fontsize=14)

    fmt = '.3f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True class', fontsize=20, fontweight='bold')
    plt.xlabel('Predicted class', fontsize=20, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{file}.png',)# dpi=600 )
    plt.clf()

# confusion matrix not colored.
#https://stackoverflow.com/questions/71574168/how-to-plot-confusion-matrix-without-color-coding/71574828#71574828
def plot_confusion_matrix_no_color(cm, classes, title,
                          normalize=False,
                          file='confusion_matrix',
                          cmap='gray_r'):
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_title = 'Confusion matrix, with normalization'
    else:
        cm_title = title

    plt.figure(figsize=(10,8))
    fmt = '.3f' if normalize else 'd'
    sns.heatmap(cm, fmt=fmt, annot=True, square=True,
                xticklabels=classes, yticklabels=classes,
                cmap=cmap, vmin=0, vmax=0,
                linewidths=0.75, linecolor='k',
                cbar=False)
    sns.despine(left=False, right=False, top=False, bottom=False)

    plt.title(cm_title, fontsize=18)
    plt.ylabel('True class', fontsize=18, fontweight='bold')
    plt.xlabel('Predicted class', fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{file}_no_color',)
    plt.clf()

#function to plot classification report
def plot_classification_report(classificationReport,
                               file='classification_report',
                               title='Classification report',
                               cmap='RdBu'):

    classificationReport = classificationReport.replace('\n\n', '\n')
    classificationReport = classificationReport.replace(' / ', '/')
    lines = classificationReport.split('\n')

    plt.figure(figsize=(10,8))
    classes, plotMat, support, class_names = [], [], [], []
    for line in lines[1:-4]:  # if you don't want avg/total result, then change [1:] into [1:-1]
        t = line.strip().split()
        if len(t) < 2:
            continue
        classes.append(t[0])
        v = [float(x) for x in t[1: len(t) - 1]]
        support.append(int(t[-1]))
        class_names.append(t[0])
        plotMat.append(v)

    plotMat = np.asarray(plotMat)
    class_labels = {0:'foot', 1:'bike', 2:'bus', 3:'car', 4:'metro'}
    #class_labels = {0:'bike', 1:'foot'}
    xticklabels = ['Precision', 'Recall', 'F1-score']
    yticklabels = ['{0} ({1})'.format(class_labels[idx], sup)
                   for idx, sup in enumerate(support)]

    plt.imshow(plotMat, interpolation='nearest', cmap=cmap, aspect='auto')
    plt.title(title, fontsize=18)
    plt.colorbar()
    plt.xticks(np.arange(3), xticklabels, )#rotation=45)
    plt.yticks(np.arange(len(classes)), yticklabels)

    upper_thresh = plotMat.min() + (plotMat.max() - plotMat.min()) / 10 * 8
    lower_thresh = plotMat.min() + (plotMat.max() - plotMat.min()) / 10 * 2
    for i, j in itertools.product(range(plotMat.shape[0]), range(plotMat.shape[1])):
        plt.text(j, i, format(plotMat[i, j], '.2f'),
                 horizontalalignment="center",
                 color="white" if (plotMat[i, j] > upper_thresh or plotMat[i, j] < lower_thresh) else "black")

    #plt.xlabel('Metrics', fontsize=18)
    #plt.ylabel('Classes', fontsize=18)
    plt.tight_layout()
    plt.savefig(f'{file}_report', )
    plt.clf()


#MAD
def mad(arr, axis=None, keepdims=True):
    median = np.median(arr, axis=axis, keepdims=True)
    mad = np.median(np.abs(arr-median),axis=axis, keepdims=keepdims)
    return mad

#features statistics
#Features statistics
def feature_statistics(data):
    print(f'\nComputing features statistics...')
    percentiles = tuple(partial(np.percentile, q=q) for q in (25, 75, 85))
    stat_function = (np.amin, np.amax, np.mean, np.std, np.median, mad, iqr) + percentiles
    data_stat = np.concatenate([func(data, axis=2, keepdims=True) for func in stat_function], axis=2)
    print('\t...features statistics calculated..!\n')
    return data_stat

# segment's features statistics
def segment_feature_statistics(data):
    #print(f'\nComputing features statistics...')
    percentiles = tuple(partial(np.percentile, q=q) for q in (25, 75, 85))
    stat_function = (np.amin, np.amax, np.mean, np.std, np.median, mad, iqr) + percentiles
    seg_data_stat = np.concatenate([func(data, axis=0, keepdims=True) for func in stat_function], axis=0)
    #print('\nFeatures statistics calculated..!\n')
    return seg_data_stat

def plot_roc_curve(y_test, y_pred, figureName):
    n_classes = len(np.unique(y_test))
    y_test = label_binarize(y_test, classes=np.arange(n_classes))
    #y_pred = label_binarize(y_pred, classes=np.arange(n_classes))
    
    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test[i], y_pred[i])
        roc_auc[i] = auc(fpr[i], tpr[i])
  
    # Compute micro-average ROC curve and ROC area
    fpr["micro"], tpr["micro"], _ = roc_curve(y_test.ravel(), y_pred.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    # First aggregate all false positive rates
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))

    # Then interpolate all ROC curves at this points
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])

    # Finally average it and compute AUC
    mean_tpr /= n_classes

    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    # Plot all ROC curves
    #plt.figure(figsize=(10,5))
    plt.figure()
    lw = 2
    plt.plot(fpr["micro"], tpr["micro"],
    label="micro-average ROC curve (area = {0:0.2f})".format(roc_auc["micro"]),
    color="deeppink", linestyle=":", linewidth=4,)

    plt.plot(fpr["macro"], tpr["macro"],
    label="macro-average ROC curve (area = {0:0.2f})".format(roc_auc["macro"]),
    color="navy", linestyle=":", linewidth=4,)

    colors = itertools.cycle(["aqua", "darkorange", "darkgreen", "yellow", "blue"])
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=lw,
            label="ROC curve of class {0} (area = {1:0.2f})".format(i, roc_auc[i]),)

    plt.plot([0, 1], [0, 1], "k--", lw=lw)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) curve")
    plt.legend()#loc="lower right")
    plt.savefig('roc_'+figureName+'.png', dpi=600) #'sns_'+alg+'.png'

def plot_scatter_classes(data, y, counter, label_names, file='scatter-plot'):
    #scatter plot of examples by class label
    for label, name in zip(counter.items(), label_names):
        row_ix = np.where(y == label[0])[0]
        plt.scatter(data[row_ix, 0], data[row_ix, 1], label=name)
    plt.tight_layout()
    plt.legend()
    plt.savefig(f'{file}', dpi=150)
    plt.clf()

def transform_data(dataframe, chunk_size=100):
    
    grouped = dataframe.groupby('id')

    # initialize accumulators
    X, y = np.zeros([0, 1, chunk_size, 4]), np.zeros([0,]) # original inpt shape: [0, 1, chunk_size, 4]

    # loop over each group (df[df.id==1] and df[df.id==2])
    for _, group in grouped:

        inputs = group.loc[:, 'speed':'bearing_rate'].values # replace 'bearing_rate' with 'acc'
        label = group.loc[:, 'travelmode'].values[0]

        # calculate number of splits
        N = (len(inputs)-1) // chunk_size

        if N > 0:
            inputs = np.array_split(
                 inputs, [chunk_size + (chunk_size*i) for i in range(N)])
        else:
            inputs = [inputs]

        # loop over splits
        for inpt in inputs:
            inpt = np.pad(
                inpt, [(0, chunk_size-len(inpt)),(0, 0)], 
                mode='constant')
            # add each inputs split to accumulators
            X = np.concatenate([X, inpt[np.newaxis, np.newaxis]], axis=0)
            y = np.concatenate([y, label[np.newaxis]], axis=0) 

    return X, y

def transformed_data_trips(dataframe, chunk_size=100, column='trip_id'):
    
    grouped = dataframe.groupby('id')

    # initialize accumulators
    X, y = np.zeros([0, 1, chunk_size, 2]), np.zeros([0,])

    # loop over each group (df[df.id==1] and df[df.id==2])
    for _, group in grouped:

        inputs = group.loc[:, 'trip_id':'segment_id'].values
        label = group.loc[:, column].values[0] # initially was trip_id here as column

        # calculate number of splits
        N = (len(inputs)-1) // chunk_size

        if N > 0:
            inputs = np.array_split(
                 inputs, [chunk_size + (chunk_size*i) for i in range(N)])
        else:
            inputs = [inputs]

        # loop over splits
        for inpt in inputs:
            inpt = np.pad(
                inpt, [(0, chunk_size-len(inpt)),(0, 0)], 
                mode='constant')
            # add each inputs split to accumulators
            X = np.concatenate([X, inpt[np.newaxis, np.newaxis]], axis=0)
            y = np.concatenate([y, label[np.newaxis]], axis=0) 

    return X, y

def plot_spectrogram(df, column_name='true_label'):
    plt.style.use(['default'])
    cmap = mcolors.ListedColormap(['r', 'b', 'w', 'y', 'c'])
    cmap.set_bad('k')

    if column_name == 'true_label':
        alg = 'grouth-truth'
        title = f'A spectrogram of Instances {alg} labels'
    else:
        alg = column_name
        title = f'A spectrogram of Instances {alg} predictions'

    #plot_data = df.drop_duplicates(['trip_id', 'segment_id'])
   # plot_data = plot_data.assign(segment_id=plot_data
   #     .groupby(['trip_id']).cumcount() +1 )

    plot_data = df # to check the impact of commenting out drop_duplicates (line 340)
    plot_data.reset_index(inplace=True, drop=True)
    
    # if column_name == 'true_label':
    #     plot_data = pd.concat([plot_data[plot_data[column_name].eq(p)]
    #         .pivot_table(index='trip_id', columns='segment_id', values=column_name) 
    #         for p in sorted(plot_data[column_name].unique())]).sort_index(axis=1)
    # else:
    #     plot_data = pd.concat([plot_data[plot_data[column_name].eq(p)]
    #         .pivot_table(index='trip_id', columns='segment_id', values=column_name) 
    #         for p in sorted(plot_data[column_name].unique())])#.sort_index(axis=1)

    plot_data = pd.concat([plot_data[plot_data[column_name].eq(p)]
        .pivot_table(index='trip_id', columns='segment_id', values=column_name) 
    for p in sorted(plot_data[column_name].unique())]).sort_index(axis=1)

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(24,8))
    sns.heatmap(plot_data, vmin=-0.5, vmax=4.5,cmap=cmap, annot=False)
    colorbar = ax.collections[0].colorbar
    colorbar.set_ticks([0, 1., 2., 3, 4])
    colorbar.set_ticklabels(['Foot', 'Bike', 'Bus', 'Car', 'Metro']) # 
    plt.title(title, fontsize=18)
    plt.ylabel('Trip', fontsize=14)
    plt.xlabel('Segments', fontsize=14)
    plt.savefig(f'{alg}', dpi=600)
    #plt.show()

def get_feature_importance(column_names, importances):
    df = pd.DataFrame({'feature': column_names,
                       'feature_importance': importances}) \
           .sort_values('feature_importance', ascending = False) \
           .reset_index(drop = True)
    return df

def plot_feature_importance(imp_df, n_features=10, title='title', format='png'):
    imp_df.columns = ['feature', 'feature_importance']
    imp_df = imp_df.head(n_features) # <-- top n features
    plt.figure(figsize=(8,9), layout="constrained") # figsize=(15,16)
    b = sns.barplot(x = 'feature_importance', y ='feature', data = imp_df, orient = 'h', color = 'royalblue') \
    #b.axes.set_title("Title", fontsize=50)  y ='feature',
    b.set_xlabel("Importance", fontsize=30)
    b.set_ylabel("Feature",)# fontsize=30)
    b.tick_params(labelsize=26)
    b.xaxis.set_major_formatter(tkr.FormatStrFormatter('%.2f'))
    b.xaxis.set_ticks(np.arange(0.00, 0.14, 0.02))


    plt.title(title, fontsize=35)
    #plt.xlabel('feature_importances', fontsize=16)
    #plt.ylabel('feature', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'feature_importances.{format}', dpi=600,)# format=format)

def shap_feature_importance(model, Xtest, type=None):
    start_time = time.time()
    print('Computing SHAP feature importance, please wait...')
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(Xtest)

    if type == 'bar':
        class_names = {0:'foot', 1:'bike', 2:'bus', 3:'car', 4:'metro'}
        shap.summary_plot(shap_values, Xtest.values, plot_type='bar', \
            class_names = class_names, feature_names = Xtest.columns)
    else:
        shap.summary_plot(shap_values[1], Xtest.values, feature_names = \
            Xtest.columns)
    plt.savefig('shap-feature-importance', dpi=600)
    end_time = time.time()
    print(f'Duration:  {1000 * (end_time - start_time)} ms')

def modified_transform_data(dataframe, chunk_size=100):
    # group data by 'id'
    grouped = dataframe.groupby('id')
    # initialize lists to store transformed data
    X, y = [], []

    # loop over each group (df[df.id==1] and df[df.id==2])
    for _, group in grouped:
        # get input and label data for group
        inputs = group.loc[:, 'speed':'bearing_rate'].values 
        label = group.loc[:, 'travelmode'].values[0]

        # calculate number of splits
        N = (len(inputs)-1) // chunk_size

        if N > 0:
            # split input data into chunks
            inputs = np.array_split(
             inputs, [chunk_size + (chunk_size*i) for i in range(N)])
        else:
            inputs = [inputs]

        # loop over splits
        for inpt in inputs:
            # pad input data to have a chunk size of chunk_size
            inpt = np.pad(
            inpt, [(0, chunk_size-len(inpt)),(0, 0)], 
                mode='constant')
            # add each input split and corresponding label to lists
            X.append(inpt)
            y.append(label)

    # convert lists to numpy arrays
    X = np.array(X)
    y = np.array(y)
    X = X.reshape((X.shape[0], 1, *X.shape[1:]))  # <-- THIS LINE

    return X, y

def modified_trips_aggr(dataframe, chunk_size=100, column='trip_id',
     index1='user_id', index2='segment_id'):
    # group data by 'id'
    grouped = dataframe.groupby('id')
    # initialize lists to store transformed data
    X, y = [], []

    # loop over each group (df[df.id==1] and df[df.id==2])
    for _, group in grouped:
        # get input and label data for group
        inputs = group.loc[:, index1:index2].values 
        label = group.loc[:, column].values[0]

        # calculate number of splits
        N = (len(inputs)-1) // chunk_size

        if N > 0:
            # split input data into chunks
            inputs = np.array_split(
             inputs, [chunk_size + (chunk_size*i) for i in range(N)])
        else:
            inputs = [inputs]

        # loop over splits
        for inpt in inputs:
            # pad input data to have a chunk size of chunk_size
            inpt = np.pad(
            inpt, [(0, chunk_size-len(inpt)),(0, 0)], 
                mode='constant')
            # add each input split and corresponding label to lists
            X.append(inpt)
            y.append(label)

    # convert lists to numpy arrays
    X = np.array(X)
    y = np.array(y)
    X = X.reshape((X.shape[0], 1, *X.shape[1:]))  # shape output!

    return X, y

def plot_sequential_feature_selection(
    df,
    figsize=None,
    kind="std_dev",
    color="blue",
    bcolor="steelblue",
    marker="o",
    alpha=0.2,
    ylabel="Performance",
    confidence_interval=0.95,):
    """Plot feature selection results.
        For usage examples, please see
    https://rasbt.github.io/mlxtend/user_guide/plotting/plot_sequential_feature_selection/
    """
    allowed = {"std_dev", "std_err", "ci", None}
    if kind not in allowed:
        raise AttributeError("kind not in %s" % allowed)

    # fig = plt.figure()
    if figsize is not None:
        fig = plt.subplots(figsize=figsize)
    else:
        fig = plt.subplots()

    # df = df[df[['chosen-feature']].notnull().all(1)] # eliminate nan chosen-feature
    df["added-feature"].fillna('-----', inplace=True)
    metric_dict = df.T
    k_feat = sorted(metric_dict.keys())
    avg = [metric_dict[k]["avg_score"] for k in k_feat]
    labels = [metric_dict[k]["added-feature"] for k in k_feat]

    if kind:
        upper, lower = [], []
        if kind == "ci":
            kind = "ci_bound"

        for k in k_feat:
            upper.append(metric_dict[k]["avg_score"] + metric_dict[k][kind])
            lower.append(metric_dict[k]["avg_score"] - metric_dict[k][kind])

        plt.fill_between(k_feat, upper, lower, alpha=alpha, color=bcolor, lw=1)

        if kind == "ci_bound":
            kind = "Confidence Interval (%d%%)" % (confidence_interval * 100)

    plt.plot(k_feat, avg, color=color, marker=marker)
    # plt.title('Feature Evolution', fontsize=18)
    plt.ylabel(ylabel)
    plt.xlabel("Feature", fontsize=18)
    feature_min =  len(metric_dict[k_feat[0]]["feature_idx"]) #0 #
    feature_max = metric_dict[k_feat[-1]]["feature_idx"] #len(metric_dict[k_feat[-1]]["feature_idx"]) #50  #
    feature_max = len(literal_eval(feature_max))
    #input(print(feature_max))
    # plt.xticks(range(feature_min, feature_max + 1), range(feature_min + 1, feature_max + 2),
    #     labels=labels, fontsize=12, rotation=90)
    # plt.xticks(ticks=np.arange(len(df)),  fontsize=14, rotation=90)
    plt.xticks(ticks=np.arange(len(df)), labels=df['added-feature'], fontsize=14, rotation=90)
    plt.grid()
    plt.tight_layout()
    return fig

def correlation_heatmap(data):
  correlations = data.corr()

  fig, ax = plt.subplots(figsize=(27,27), layout="constrained")
  ax = sns.heatmap(correlations,   fmt='.2f', # vmax=1.0, vmin=-1.0, #center=0,
    square=True, linewidths=.5, annot=False,)# cbar_kws={"shrink": .70})
  # ax.set_xticklabels(ax.get_xticklabels(), rotation = 90, fontsize = 14)
  # plt.tight_layout()
  plt.savefig('correlations')
  plt.show()

def parse_plt_file(filename, user_no=10):
    # Define custom column names
    columns = ['lat', 'lon', 'datetime']

    # Initialize empty lists to store data
    data = {col: [] for col in columns}

    # Open the file
    with open(filename, 'r') as file:
        # Iterate through each line in the file
        for line in file:
            # Skip the lines that need to be skipped
            if line.strip() in ['Geolife trajectory', 'WGS 84', 'Altitude is in Feet', 'Reserved 3', '0,2,255,My Track,0,0,2,8421376', '0']:
                continue
            # Split the line by commas
            parts = line.strip().split(',')
            # Check if the line has the expected number of parts
            if len(parts) != 7:
                continue
            # Extract values and append to respective lists
            data['lat'].append(float(parts[0]))
            data['lon'].append(float(parts[1]))
            # Combine date and time and append to the list
            datetime_str = f"{parts[5]} {parts[6]}"
            data['datetime'].append(datetime_str)

    # Create DataFrame from the collected data
    df = pd.DataFrame(data, columns=columns)
    
    # Convert 'datetime' column to datetime dtype
    df['datetime'] = pd.to_datetime(df['datetime'])
    # Convert 'datetime' to Unix timestamp and add it as 'timestamp' column
    df['timestamp'] = df['datetime'].astype(int) // 10**9
    
    df['user'] = user_no
    # Reorder columns
    df = df[['user', 'lat', 'lon', 'datetime']]

    return df

def read_label(filename):
    # Load the data into a DataFrame and parse the first two columns as datetime
    df = pd.read_csv(filename, sep='\t', parse_dates=[0, 1])

    # Add a 'trip' column initialized with 1
    df['trip-id'] = 1

    # Iterate over rows and update 'trip' column based on time differences
    for i in range(1, len(df)):
        time_diff = df.loc[i, 'Start Time'] - df.loc[i-1, 'End Time']
        if time_diff.total_seconds() > 30 * 60:  # More than 30 minutes
            df.loc[i, 'trip-id'] = df.loc[i-1, 'trip-id'] + 1
        else:
            df.loc[i, 'trip-id'] = df.loc[i-1, 'trip-id']

    # Add a 'segment' column initialized with 1
    df['segment-id'] = 1

    # Iterate over rows and update 'segment' column based on 'Transportation Mode' and 'trip' columns
    for i in range(1, len(df)):
        if df.loc[i, 'trip-id'] != df.loc[i-1, 'trip-id']:
            df.loc[i, 'segment-id'] = 1
        elif df.loc[i, 'Transportation Mode'] != df.loc[i-1, 'Transportation Mode']:
            df.loc[i, 'segment-id'] = df.loc[i-1, 'segment-id'] + 1
        else:
            df.loc[i, 'segment-id'] = df.loc[i-1, 'segment-id']

    df.rename(columns={"Transportation Mode": "Mode"}, inplace=True)

    return df

def update_data_df(data_df, label_df):
    # Sort data_df by datetime
    data_df_sorted = data_df.sort_values('datetime')

    # Merge data_df and label_df based on datetime condition with inner join
    merged_df = pd.merge_asof(data_df_sorted, label_df, left_on='datetime', right_on='Start Time', 
        direction='backward', allow_exact_matches=False)

    # Drop rows with NaN values in 'Mode' column
    merged_df.dropna(subset=['Mode'], inplace=True)

    # Convert 'trip-id' and 'segment-id' columns to integers
    merged_df['trip-id'] = merged_df['trip-id'].astype(int)
    merged_df['segment-id'] = merged_df['segment-id'].astype(int)

    # Drop unnecessary columns
    merged_df.drop(columns=['Start Time', 'End Time'], inplace=True)
    merged_df.reset_index(inplace=True)
    
    # Add a new column 'id' as a combination of 'user', 'trip-id', and 'segment-id'
    merged_df['id'] = merged_df['user'].astype(str) + merged_df['trip-id'].astype(str) + merged_df['segment-id'].astype(str)
    # Convert the 'id' column to integers
    merged_df['id'] = merged_df['id'].astype(int)

    # Reorder columns
    merged_df = merged_df[['id', 'user', 'trip-id', 'segment-id', 'lat', 'lon', 'datetime', 'Mode']]

    return merged_df

# -- helper functions..!
def fft_transform(data):
    print(f'\tComputing fourier transform of input data ...')
    fourier = fft(data, axis=2)
    magnitude = np.abs(fourier)
    # return half of FTT frequncies
    half_magnitude = my_array_slice(magnitude, 2)

    return half_magnitude

def my_array_slice(a, axis=1):
    l = a.shape[axis]//2
    return a.take(range(l), axis=axis)

def top_n_fft_components(X, n_component=10):
    print(f'Top {n_component} FFT components...')
    # Apply FFT along the third dimension
    X_fft = fft_transform(X)
    # Find the indices of the top n frequency components for each instance
    top_indices = np.argsort(X_fft, axis=2)[:, :, -n_component:]
    # Extract the top n frequency components for each instance
    top_fft_components = np.take_along_axis(X_fft, top_indices, axis=2)
    # Reverse the elements along the third dimension
    top_fft_components = np.flip(top_fft_components, axis=2)

    return top_fft_components, top_indices

def overlapping_matrix(confusion_matrix):
    """
     Comfute the class overlapping from confusion matrix
    """
    # Normalise overlap matrix
    row_sums = confusion_matrix.sum(axis=1)
    normalised_mat = confusion_matrix / row_sums[:, np.newaxis]

    # Compute class overlap matrix
    n_classes = len(confusion_matrix)
    overlap_matrix = np.zeros((n_classes, n_classes))
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j:
                overlap_matrix[i, j] = (normalised_mat[i,j] + normalised_mat[j,i]) /2
            else:
                overlap_matrix[i,j] = 1

    return overlap_matrix

def plot_confusion_matrix_from_csv(csv_path,true_col='true_label',pred_col='prediction',normalize='true',   # None | 'true' | 'pred' | 'all'
    title='Confusion Matrix', figsize=(6, 5), cmap='Blues', save_path=None, dpi=600 ):
    """
    Load predictions from a CSV file and plot a confusion matrix.

    CSV must contain columns:
        - true_label
        - prediction

    Label mapping:
        0: Foot
        1: Bike
        2: Bus
        3: Car
        4: Metro
    """

    # Load CSV
    df = pd.read_csv(csv_path)

    y_true = df[true_col]
    y_pred = df[pred_col]

    # Fixed labels and names
    labels = [0, 1, 2, 3, 4]
    label_names = ['Foot', 'Bike', 'Bus', 'Car', 'Metro']

    # Compute confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
        normalize=normalize
    )

    # Plot
    fig, ax = plt.subplots(figsize=figsize)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_names
    )

    disp.plot(
        ax=ax,
        cmap=cmap,
        colorbar=True,
        values_format='.2f' if normalize else 'd'
    )

    # Formatting
    ax.set_title(title, fontsize=16)
    ax.set_xlabel('Predicted label', fontsize=14)
    ax.set_ylabel('True label', fontsize=14)

    ax.tick_params(axis='x', labelsize=12, rotation=45)
    ax.tick_params(axis='y', labelsize=12)

    plt.tight_layout()

    # Save if requested
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')


def plot_classification_report_heatmap(
    y_true,
    y_pred,
    class_names,
    figsize=(6, 4),
   # title='Classification Report (Heatmap)',
    save_path=None
):
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    df = pd.DataFrame(report).T
    df = df.loc[class_names, ['precision', 'recall', 'f1-score']]

    plt.figure(figsize=figsize)
    sns.heatmap(
        df,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        cbar=True,
        vmin=0,
        vmax=1
    )

    plt.title(title, fontsize=16)
    plt.xlabel('Metric', fontsize=14)
    plt.ylabel('Class', fontsize=14)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')