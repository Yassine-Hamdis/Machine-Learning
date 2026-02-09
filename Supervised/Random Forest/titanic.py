from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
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

# 8. Train Random Forest classifier

forest_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
forest_model.fit(X_train, y_train)

y_pred_forest = forest_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_forest))
print("Classification Report:\n", classification_report(y_test, y_pred_forest))


################ visualization
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import plot_tree
# plt.figure(figsize=(12,8))
# plot_tree(forest_model.estimators_[0], feature_names=df.columns[1:], class_names=["Not Survived", "Survived"], filled=True)
# plt.show()


# import matplotlib.pyplot as plt
# import seaborn as sns
# importances = forest_model.feature_importances_
# features = df.columns[1:]  # exclude 'Survived'
# sns.barplot(x=importances, y=features)
# plt.title("Feature Importances in Random Forest")
# plt.show()


# from sklearn.inspection import PartialDependenceDisplay
# PartialDependenceDisplay.from_estimator(forest_model, X_train, features=[0, 1])
# plt.show()


# for i in range(3):  # Show first 3 trees
#     plt.figure(figsize=(12,8))
#     plot_tree(forest_model.estimators_[i], feature_names=df.columns[1:], class_names=["Not Survived", "Survived"], filled=True)
#     plt.title(f"Tree {i}")
#     plt.show()


# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# print("xxxxxxxxxxxxxxxxxx")
# cm = confusion_matrix(y_test, y_pred_forest)
# disp = ConfusionMatrixDisplay(confusion_matrix=cm)
# disp.plot()
# plt.show()
# print("xxxxxxxxxxxxxxxxxx")



from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

y_prob = forest_model.predict_proba(X_test)[:, 1]  # only for positive class
fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr, label='ROC Curve')
plt.plot([0,1], [0,1], 'k--', label='Random')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

print("AUC:", roc_auc_score(y_test, y_prob))
