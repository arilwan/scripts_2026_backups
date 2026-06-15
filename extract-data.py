import psycopg2
import csv

conn = psycopg2.connect(
    dbname="your_database", user="your_user", password="your_password", host="your_host", port="your_port"
)
cursor = conn.cursor()

query = """
    SELECT st.trip_id, 
           sm.user_id, 
           st.session_ids, 
           sm.seconds, 
           sm.lat, 
           sm.lon, 
           st.travelmode
    FROM akil.single_trips st
    JOIN akil.smf2016_raw_data sm
    ON st.session_ids @> ARRAY[sm.session_id] -- Adjust this line if necessary
    WHERE st.travelmode = 'metro'
"""

cursor.execute(query)
rows = cursor.fetchall()

with open('data-file.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['trip_id', 'user_id', 'session_ids', 'seconds', 'lat', 'lon', 'travelmode'])  # Header row
    writer.writerows(rows)

cursor.close()
conn.close()

