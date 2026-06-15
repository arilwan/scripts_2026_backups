import skmob
import pandas as pd 
import numpy as np 

#cd SMF2016

df = pd.read_csv('metro-trips.csv')

#df['trip_id'].nunique(); df['user_id'].nunique()

# seconds -> datetime
df['datetime'] = pd.to_datatime(df['seconds'], unit='s')
df.drop(columns=['seconds'], inplace=True)

#round datetime to nearest 100th second
df['datetime'] = df['datetime'].apply(lambda x: x.round('10ms'))

tdf = skmob.TrajDataFrame(df, trajectory_id='trip_id', user_id='user_id', latitude='lat', 
                          longitude='lon', datetime='datetime')

# Define the cutoff date
cutoff_date = pd.Timestamp('2016-04-21 23:59:59')

df_train = df[df['datetime'] <= cutoff_date]
tdf_train = skmob.TrajDataFrame(df_train, trajectory_id='trip_id', user_id='user_id', latitude='lat', 
                          longitude='lon', datetime='datetime')

df_test  = df[df['datetime'] > cutoff_date]
tdf_test = skmob.TrajDataFrame(df_test, trajectory_id='trip_id', user_id='user_id', latitude='lat', 
                          longitude='lon', datetime='datetime')

#single_trip = df[df['trip_id']==534485].copy()

#single_trip =  skmob.TrajDataFrame(single_trip, trajectory_id='trip_id', user_id='user_id', latitude='lat', 
#                          longitude='lon', datetime='datetime')
#type(single_trip)
#single_trip.plot_trajectory(zoom=10, weight=3, opacity=0.9, )#tiles='Stamen Toner')
tdf.plot_trajectory(zoom=15, weight=3, opacity=0.9,max_users=10)# tiles='Stamen Toner')