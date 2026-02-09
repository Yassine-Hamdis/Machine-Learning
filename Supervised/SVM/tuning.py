import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# Step 1: Load data
X, y = make_moons(n_samples=300, noise=0.2, random_state=42)

# Step 2: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Standardize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 4: Define param grid
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [0.01, 0.1, 1, 10]
}

# Step 5: GridSearch
grid = GridSearchCV(SVC(kernel='rbf'), param_grid, cv=5)
grid.fit(X_train_scaled, y_train)

print(f"Best parameters: {grid.best_params_}")
print(f"Best cross-validation score: {grid.best_score_:.2f}")

# Step 6: Evaluate on test
y_pred = grid.predict(X_test_scaled)

# y_pred = grid.best_estimator_.predict(X_test_scaled)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title("Confusion Matrix")
plt.show()

# save the model
import mlflow
import mlflow.sklearn
mlflow.set_experiment("SVM_Tuning_Experiment")
with mlflow.start_run():
    mlflow.log_params(grid.best_params_)
    mlflow.log_metric("best_score", grid.best_score_)
    mlflow.sklearn.log_model(grid.best_estimator_, "model")
    print("Model saved in MLflow!")
    
    
# load the model
# model_uri = "runs:/<run_id>/model"
# loaded_model = mlflow.sklearn.load_model(model_uri)



# Step 7: Visualize decision boundary
def plot_decision_boundary(model, X, y):
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.8)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k')
    plt.title("SVM Decision Boundary")
    plt.show()

plot_decision_boundary(grid.best_estimator_, X_test_scaled, y_test)
