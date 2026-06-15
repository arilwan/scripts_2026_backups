import joblib
import helpers as hp 
import numpy as np

def load_and_preprocess_data(data_path):
    """
    Loads dataset from a joblib file and slices the features.
    """
    with open(data_path, 'rb') as file:
        xtrain, xtest, ytrain, ytest = joblib.load(file)

    # Slicing to keep only the first 4 features/channels
    xtrain = xtrain[..., :4]
    xtest = xtest[..., :4]
    # Safer: Removes only the dimension at index 1
    xtrain = xtrain.squeeze(axis=1)
    xtest  = xtest.squeeze(axis=1)

    return xtrain, xtest, ytrain, ytest

def split_into_segments(x, y):
    """
    Split instances into contiguous segments based on label changes.

    Returns:
        segments: list of (x_segment, label)
    """
    segments = []

    start = 0
    N = len(y)

    for i in range(1, N):
        if y[i] != y[i - 1]:
            segments.append((x[start:i], y[start]))
            start = i

    # last segment
    segments.append((x[start:N], y[start]))

    return segments

def overlap_instances_within_segments(segments, stride):
    X_new, y_new = [], []

    for x_seg, label in segments:
        n = x_seg.shape[0]

        for i in range(0, n, stride):
            X_new.append(x_seg[i])
            y_new.append(label)

    return np.array(X_new), np.array(y_new)

def window_segments(segments, window_size, stride):
    X, y = [], []

    for x_seg, label in segments:
        n = x_seg.shape[0]

        if n < window_size:
            continue

        for i in range(0, n - window_size + 1, stride):
            X.append(x_seg[i:i+window_size])
            y.append(label)

    return np.array(X), np.array(y)


data_dir = 'data/features-instances.pkl'

xtrain, xtest, ytrain, ytest = load_and_preprocess_data(data_dir)
# print(xtrain.shape)
segments = split_into_segments(xtrain, ytrain)
# print(segments[0][0].shape)
# Instance distrib.
# hp.class_distrib(ytrain)


# X_new, y_new = overlap_instances_within_segments(
#     segments,
#     stride=3   # or 2, 3, etc.
# )

# print(X_new.shape)  # (new_instances, 100, 4)

Xw, yw = window_segments(
    segments,
    window_size=5,   # number of instances
    stride=2
)

print(Xw.shape)
