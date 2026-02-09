import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# 1. Simulate normal behavior
np.random.seed(42)
n_samples = 300

cpu = np.random.normal(50, 10, n_samples)           # %
memory = np.random.normal(60, 15, n_samples)        # %
disk_io = np.random.normal(100, 30, n_samples)      # MB/s
net_io = np.random.normal(80, 20, n_samples)        # MB/s

# Inject some anomalies
n_anomalies = 10
cpu[:n_anomalies] = np.random.uniform(90, 100, n_anomalies)
memory[:n_anomalies] = np.random.uniform(90, 100, n_anomalies)
disk_io[:n_anomalies] = np.random.uniform(200, 300, n_anomalies)
net_io[:n_anomalies] = np.random.uniform(150, 250, n_anomalies)

df = pd.DataFrame({
    'CPU': cpu,
    'Memory': memory,
    'Disk_IO': disk_io,
    'Network_IO': net_io
})

print("📊 Sample of telemetry data:")
print(df.head())

from sklearn.metrics import silhouette_score

# 2. Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# 3. PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# 4. KMeans clustering
k = 3  # Assume 3 types of behavior (normal, high-load, anomaly)
kmeans = KMeans(n_clusters=k, random_state=42)
labels = kmeans.fit_predict(X_scaled)

# 5. Plot results
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', s=40)
plt.title("Clustered Cloud Resource Usage (KMeans + PCA)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.grid(True)
plt.show()

# Add clusters to original data
df['Cluster'] = labels

# Let's view possible anomaly cluster
print("\n📌 Cluster sizes:")
print(df['Cluster'].value_counts())
