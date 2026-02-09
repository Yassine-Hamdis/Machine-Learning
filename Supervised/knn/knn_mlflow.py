import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn

# Load your dataset (modify path or use your existing df)
df = pd.read_csv("will_get_ai_job.csv")  # Replace with your cleaned version

# Feature-target split
X = df.drop("will_get_ai_job", axis=1)
y = df["will_get_ai_job"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Setup MLflow experiment (name it whatever you like)
mlflow.set_experiment("KNN_AI_Job_Prediction")

with mlflow.start_run():
    # Define parameter grid
    param_grid = {"n_neighbors": list(range(1, 21))}

    # Initialize model
    knn = KNeighborsClassifier()

    # Search for best k
    grid = GridSearchCV(knn, param_grid, cv=5)
    grid.fit(X_train, y_train)

    # Best model
    best_k = grid.best_params_["n_neighbors"]
    best_model = grid.best_estimator_
    
    # Test accuracy
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Log to MLflow
    mlflow.log_param("best_k", best_k)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(best_model, "model")

    print(f"✅ Best K: {best_k}")
    print(f"✅ Test Accuracy: {accuracy:.4f}")
