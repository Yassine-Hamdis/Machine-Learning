import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# 2. Select features and drop useless columns
df = df[["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]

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

# 8. Train logistic regression
model = LogisticRegression()
model.fit(X_train, y_train)

# 9. Predict and evaluate
y_pred = model.predict(X_test)

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

#################################

coefficients = pd.DataFrame({
    "Feature": df.columns[1:],  # exclude 'Survived'
    "Coefficient": model.coef_[0]
}).sort_values(by="Coefficient", ascending=False)

print("\nModel Coefficients:\n", coefficients)

##################################

import matplotlib.pyplot as plt
import seaborn as sns  

sns.catplot(data=df, x="Age", y="Survived", kind="box", hue="Sex")
plt.title("Survival by ")
plt.show()