from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
import numpy as np

# 1. Create dummy classification dataset
X, y = make_classification(n_samples=300, n_features=5, n_informative=3, 
                           n_redundant=0, n_classes=2, random_state=42)

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. Scale features (IMPORTANT for KNN)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Loop through different K values
k_range = range(1, 31)
k_scores = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train, y_train, cv=5, scoring='accuracy')
    k_scores.append(scores.mean())

# 5. Plot results
plt.figure(figsize=(10, 6))
plt.plot(k_range, k_scores, marker='o', linestyle='dashed', color='blue')
plt.title("KNN: Cross-Validated Accuracy vs K")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Accuracy")
plt.grid(True)
plt.show()

# 6. Best K
best_k = k_range[np.argmax(k_scores)]
print(f" Best K is: {best_k} with accuracy: {max(k_scores):.4f}")

# 7. Train final model
final_knn = KNeighborsClassifier(n_neighbors=best_k)
final_knn.fit(X_train, y_train)

# 8. Evaluate on test set
test_acc = final_knn.score(X_test, y_test)
print(f" Test Accuracy with K={best_k}: {test_acc:.4f}")
