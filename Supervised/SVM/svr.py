import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVR

# Generate nonlinear data
X = np.sort(5 * np.random.rand(100, 1), axis=0)
y = np.sin(X).ravel()

# Add noise
y[::5] += 0.5 * (0.5 - np.random.rand(20))

# Fit SVR with RBF Kernel
svr_rbf = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
svr_rbf.fit(X, y)

plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='darkorange', label='data')
plt.plot(X, svr_rbf.predict(X), color='navy', lw=2, label='SVR (RBF)')
plt.xlabel('X')
plt.ylabel('y')
plt.title('SVR with RBF Kernel')
plt.legend()
plt.grid(True)
plt.show()
