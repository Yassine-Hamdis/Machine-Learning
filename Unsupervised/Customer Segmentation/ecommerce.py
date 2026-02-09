import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# 1. Generate synthetic customer data
np.random.seed(42)
n_customers = 200

ages = np.random.randint(18, 65, n_customers)
income = np.random.randint(15, 150, n_customers)  # Annual income in k$
spending_score = np.random.randint(1, 101, n_customers)  # 1–100

df = pd.DataFrame({
    'Age': ages,
    'Annual Income (k$)': income,
    'Spending Score': spending_score
})

print("📊 Sample of generated customer data:")
print(df.head())

# 2. Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# 3. Elbow Method to find best k
inertias = []
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_data)
    inertias.append(kmeans.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(k_range, inertias, 'bo-')
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal k")
plt.grid(True)
plt.show()

# 4. Silhouette Score for each k
print("\nSilhouette Scores:")
for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(scaled_data)
    score = silhouette_score(scaled_data, labels)
    print(f"k = {k} | Silhouette Score = {score:.3f}")
    
best_k = np.argmax([silhouette_score(scaled_data, KMeans(n_clusters=k, random_state=42).fit_predict(scaled_data)) for k in range(2, 11)]) + 2
print("\nBest k based on Silhouette Score:", best_k)

# Based on elbow + silhouette (say k=5)
kmeans = KMeans(n_clusters=6, random_state=42)
labels = kmeans.fit_predict(scaled_data)

# Add labels to DataFrame
df['Cluster'] = labels

print("\n📊 Customer Segmentation Results:")
print(df.head())

# PCA for 2D plot
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(scaled_data)

print("\n📊 PCA Components:")
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print("PCA Components Shape:", reduced_data.shape)
print("First few PCA-transformed rows:\n", reduced_data[:5])


# Plot
plt.figure(figsize=(8, 6))
plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=labels, cmap='tab10', s=50)
plt.title("Customer Segments Visualized (PCA + KMeans)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.grid(True)
plt.show()
