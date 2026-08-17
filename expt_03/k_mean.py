# K-Means Clustering using Manhattan Distance

# Data points
points = {
    'A1': (2, 10),
    'A2': (2, 5),
    'A3': (8, 4),
    'A4': (5, 8),
    'A5': (7, 5),
    'A6': (6, 4),
    'A7': (1, 2),
    'A8': (4, 9)
}

# Initial centroids: A1, A4, A7
centroids = {
    'C1': points['A1'],
    'C2': points['A4'],
    'C3': points['A7']
}

# Manhattan distance function
def manhattan_distance(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


iteration = 1

while True:

    print("\n========== ITERATION", iteration, "==========")

    clusters = {
        'C1': [],
        'C2': [],
        'C3': []
    }

    # Assignment step
    print("\nDistances:")

    for name, point in points.items():

        distances = {}

        for cluster, centroid in centroids.items():
            distances[cluster] = manhattan_distance(point, centroid)

        nearest_cluster = min(distances, key=distances.get)

        clusters[nearest_cluster].append(name)

        print(name, point,
              "-> C1:", distances['C1'],
              "C2:", distances['C2'],
              "C3:", distances['C3'],
              "=>", nearest_cluster)

    # Display clusters
    print("\nClusters:")
    for cluster in clusters:
        print(cluster, "=", clusters[cluster])

    # Calculate new centroids
    new_centroids = {}

    for cluster, members in clusters.items():

        if len(members) > 0:

            x_mean = sum(points[p][0] for p in members) / len(members)
            y_mean = sum(points[p][1] for p in members) / len(members)

            new_centroids[cluster] = (x_mean, y_mean)

    print("\nNew Centroids:")

    for cluster, centroid in new_centroids.items():
        print(cluster, "=", centroid)

    # Check convergence
    if new_centroids == centroids:
        break

    centroids = new_centroids
    iteration += 1


print("\n================================")
print("FINAL CLUSTERS")
print("================================")

for cluster, members in clusters.items():
    print(cluster, ":", members)

print("\nFinal Centroids:")

for cluster, centroid in centroids.items():
    print(cluster, "=", centroid)