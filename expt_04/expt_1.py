import numpy as np
from sklearn.cluster import DBSCAN

# Given data points
X = np.array([
    [3, 7],  # A
    [4, 5],  # B
    [4, 6],  # C
    [6, 4],  # D
    [7, 3],  # E
    [6, 2],  # F
    [7, 2],  # G
    [8, 4]   # H
])

# DBSCAN parameters
eps = 2.5
minPts = 4

# Apply DBSCAN
dbscan = DBSCAN(eps=eps, min_samples=minPts, metric='euclidean')
labels = dbscan.fit_predict(X)

# Display results
points = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']

for point, label in zip(points, labels):
    if label == -1:
        print(point, "-> Noise")
    else:
        print(point, "-> Cluster", label + 1)

# Find core points
core_indices = dbscan.core_sample_indices_

print("\nCore Points:")
for i in core_indices:
    print(points[i])

# Noise percentage
noise_count = np.sum(labels == -1)
noise_percentage = (noise_count / len(X)) * 100

print("\nNumber of clusters:", len(set(labels)) - (1 if -1 in labels else 0))
print("Number of noise points:", noise_count)
print("Noise percentage:", noise_percentage, "%")