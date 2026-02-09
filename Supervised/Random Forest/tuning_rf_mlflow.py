import mlflow
import mlflow.sklearn

mlflow.set_experiment("AI_Job_Prediction_Tuning")

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
# 1. Load dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
print("Initial DataFrame:\n", df.head())

# 2. Select features and drop useless columns
df = df[["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]
print("Initial DataFrame:\n", df.head())

# 3. Handle missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# 4. Encode categorical columns
df['Sex'] = LabelEncoder().fit_transform(df['Sex'])         # male=1, female=0
df['Embarked'] = LabelEncoder().fit_transform(df['Embarked'])  # C=0, Q=1, S=2

# 5. Split into X, y
X = df.drop("Survived", axis=1)
y = df["Survived"]

# 6. Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 7. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)


# Define hyperparameter search space
param_dist = {
    'n_estimators': np.arange(10, 200, 10),
    'max_depth': [None] + list(np.arange(5, 30, 5)),
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False]
}


# Initialize model
rf = RandomForestClassifier(random_state=42)


# Random Search
random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_dist,
    n_iter=20,
    scoring='accuracy',
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

# Run with MLflow tracking
with mlflow.start_run(run_name="rf_random_search"):

    random_search.fit(X_train, y_train)
    best_model = random_search.best_estimator_

    y_pred = best_model.predict(X_test)

    # Log all best parameters
    mlflow.log_params(random_search.best_params_)

    # Log metrics
    mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
    mlflow.log_metric("precision", precision_score(y_test, y_pred))
    mlflow.log_metric("recall", recall_score(y_test, y_pred))
    mlflow.log_metric("f1_score", f1_score(y_test, y_pred))

    # Log model
    mlflow.sklearn.log_model(best_model, "model")

    print("Run saved in MLflow!")

# #Load the Model
# import mlflow.sklearn

# model_uri = r"real-word/ml/Supervised/Random Forest/mlruns/315972112905565410/models/m-9d50b9fef8b943e2be9e82a9f72989db/artifacts/model"

# # Load the model
# loaded_model = mlflow.sklearn.load_model(model_uri)




