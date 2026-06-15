import os, joblib
import pandas as pd
import numpy as np
import shap
import psutil

X_test = pd.read_csv('data/no-metro-testset.csv')
model_path = 'data/no-metro-model.h5'

def compute_shap_values(batch):
    print(f"Available memory: {psutil.virtual_memory().available / 1e9:.2f} GB")
    print(f"... batch size: {batch.shape}")
    return explainer.shap_values(batch)

with open(model_path, 'rb') as file:
    model = joblib.load(file)

os.chdir('SMF2016/without-metro/5-features/')

# Reduce to a manageable subset for demonstration
X_test_subset = X_test.iloc[:2000]

print(f"Model features: {len(model.feature_importances_)}")
print(f"Test features: {X_test.shape}")
print(f"Subset features: {X_test_subset.shape}")

# Smaller batches
num_chunks = 500
X_test_chunks = np.array_split(X_test_subset, num_chunks)

# Initialize TreeExplainer with a smaller background dataset
background_data = X_test.sample(100)
explainer = shap.TreeExplainer(model, approximate=True)

# Sequential computation with incremental saving
for i, chunk in enumerate(X_test_chunks):
    print(f"\nProcessing chunk {i + 1}/{num_chunks}...")
    shap_values_chunk = compute_shap_values(chunk)
    np.save(f"shap_values_chunk_{i}.npy", shap_values_chunk)  # Save to disk

# Combine all saved SHAP values
shap_values = np.vstack([np.load(f"shap_values_chunk_{i}.npy") for i in range(num_chunks)])
print(f"SHAP values computed for {shap_values.shape[0]} samples.")

# Save the combined SHAP values
combined_filename = "shap_values_combined.npy"
np.save(combined_filename, shap_values)
print(f"Combined SHAP values saved to {combined_filename}")

# Delete individual batch files
for i in range(num_chunks):
    batch_filename = f"shap_values_chunk_{i}.npy"
    if os.path.exists(batch_filename):
        os.remove(batch_filename)
        print(f"Deleted: {batch_filename}")
    else:
        print(f"File not found: {batch_filename}")
