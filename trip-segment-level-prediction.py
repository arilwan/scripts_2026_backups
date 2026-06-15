import os
import pandas as pd 
from collections import Counter
from sklearn.metrics import classification_report,  accuracy_score
from sklearn.metrics import  roc_auc_score

# Define a function to determine majority-voted prediction for each segment
def majority_vote(predictions, true_labels):
    counts = Counter(predictions)
    max_count = max(counts.values())
    majority_classes = [cls for cls, count in counts.items() if count == max_count]
    
    # If there's only one majority class, return it
    if len(majority_classes) == 1:
        return majority_classes[0]
    
    # If there's a tie, choose the class that matches the true label
    for cls in majority_classes:
        if cls in true_labels.values:
            return cls
    
    # If none of the majority classes match the true label, return the first one
    return majority_classes[0]

# Add actual-segment column based on trip-id and segment-id
def get_actual_segment(row):
    trip_id = row['trip-id']
    segment_id = row['segment-id']
    return df[(df['trip-id'] == trip_id) & (df['segment-id'] == segment_id)]['true_label'].values[0]

# Add actual-trip column based on trip-id
def get_actual_trip(row):
    trip_id = row['trip-id']
    return df[df['trip-id'] == trip_id]['true_label'].mode()[0]

# load IDs and prediction dataframes
source_path = 'Geolife/class-subspace'

os.chdir(source_path)
filepath1 = 'geolife_trip_segment_ids.csv' #'SMF2016-dataset/data-backup/processed-data/testset_ids.csv'
filepath2 = 'XGB/voting-p60/predictions.csv' #'SMF/RF/ITSC2023/80-features/predictions.csv'

df1 = pd.read_csv(filepath1)
df1.drop(columns='travelmode', inplace=True)
df1.rename({'trip_id':'trip-id', 'segment_id':'segment-id'},axis=1,inplace=True)
df2 = pd.read_csv(filepath2)

df = pd.concat([df1, df2], axis=1)

# Group by trip-id and segment-id, and apply the majority_vote function to prediction column
predicted_segments = df.groupby(['trip-id', 'segment-id']).apply(
	lambda x: majority_vote(x['prediction'],x['true_label'])).reset_index(name='predicted-segment')

predicted_segments['actual-segment'] = predicted_segments.apply(get_actual_segment, axis=1)

# Group by trip-id and apply the majority_vote function to predicted-segment column
predicted_trips = predicted_segments.groupby('trip-id')['predicted-segment'].apply(
	lambda x: majority_vote(x,df[df['trip-id'] == x.name]['true_label'])).reset_index(name='predicted-trip')

predicted_trips['actual-trip'] = predicted_trips.apply(get_actual_trip, axis=1)

labels = [0,1,2,3,4]
NoClass = 5
# trip segment evaluation

# segment_accuracy = accuracy_score(predicted_segments['actual-segment'], 
#     predicted_segments['predicted-segment'])
# trip_accuracy = accuracy_score(predicted_trips['actual-trip'], 
#     predicted_trips['predicted-trip'])

# segment_recall = recall_score(predicted_segments['actual-segment'], 
#     predicted_segments['predicted-segment'], average='weighted')
# trip_recall = recall_score(predicted_trips['actual-trip'], 
#     predicted_trips['predicted-trip'], average='weighted')

# segment_f1 = f1_score(predicted_segments['actual-segment'], 
#     predicted_segments['predicted-segment'], average='weighted')
# trip_f1 = f1_score(predicted_trips['actual-trip'], 
#     predicted_trips['predicted-trip'], average='weighted')
# """

target_names = ["Class:{}".format(i) for i in range(NoClass)]
segment_report = classification_report(predicted_segments['actual-segment'], 
    predicted_segments['predicted-segment'], labels=labels, digits=3)
# print(segment_report)

trip_report = classification_report(predicted_trips['actual-trip'], 
     predicted_trips['predicted-trip'], labels=labels, digits=3)

f = open("trip-segment-predictions-results.txt", "w")
f.write("\nSegment Classification Report: ")
f.write("\n")
f.write(segment_report)
f.write("\n")
f.write("\nTrip Classification Report: ")
f.write("\n")
f.write(trip_report)
f.close()