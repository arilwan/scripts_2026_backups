import pandas as pd
from scipy.stats import friedmanchisquare

# Load your data
df = pd.read_csv('new_splits/new_splits_results.csv')

# Define the methods (columns) to compare
methods = ['SFFS', 'MI', 'Boruta', 'CS']

# Perform Friedman Test
# friedmanchisquare expects each input to be a column of scores across N samples
stat, p_value = friedmanchisquare(df['SFFS'], df['MI'], df['Boruta'], df['CS'])

# Calculate Average Ranks (crucial for reporting)
ranks = df[methods].rank(axis=1, ascending=False)
avg_ranks = ranks.mean()

print(f"Friedman Statistic (chi-squared): {stat:.4f}")
print(f"P-value: {p_value:.4f}")
print("\nAverage Ranks (lower is better performance):")
print(avg_ranks)