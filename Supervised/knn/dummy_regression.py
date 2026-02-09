import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Generate synthetic regression data
X, y = make_regression(n_samples=200, n_features=1, noise=25, random_state=42)

# Step 2: Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Try different values of k
errors = []
k_values = range(1, 21)

for k in k_values:
    model = KNeighborsRegressor(n_neighbors=k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    errors.append(mse)

# Step 4: Plot MSE vs K
plt.plot(k_values, errors, marker='o')
plt.xlabel("k (Number of Neighbors)")
plt.ylabel("Mean Squared Error")
plt.title("KNN Regression: MSE vs k")
plt.grid()
plt.show()

# Step 5: Choose best k
best_k = k_values[np.argmin(errors)]
print(f"✅ Best k: {best_k} with MSE: {min(errors):.2f}")

# Step 6: Final Model
model = KNeighborsRegressor(n_neighbors=best_k)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Step 7: Evaluate
print("R2 Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

# Step 8: Visualize predictions
plt.scatter(X_test, y_test, color='blue', label='True')
plt.scatter(X_test, y_pred, color='red', label='Predicted')
plt.legend()
plt.title("KNN Regression - True vs Predicted")
plt.show()
