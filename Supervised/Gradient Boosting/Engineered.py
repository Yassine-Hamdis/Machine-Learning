from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
import numpy as np
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load Titanic dataset
titanic = sns.load_dataset('titanic')
features = ['pclass', 'sex', 'age', 'fare', 'sibsp', 'parch', 'embarked']
target = 'survived'

# Drop rows with missing target
df = titanic[features + [target]].dropna(subset=[target])

# Fill missing
df['age'] = df['age'].fillna(df['age'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

# =============== Baseline Dataset (minimal cleaning) ===============
baseline_df = df.copy()
baseline_df['sex'] = baseline_df['sex'].map({'male': 0, 'female': 1})
baseline_df['embarked'] = baseline_df['embarked'].map({'S': 0, 'C': 1, 'Q': 2})

X_base = baseline_df[features]
y = baseline_df[target]

X_train_base, X_valid_base, y_train_base, y_valid_base = train_test_split(X_base, y, test_size=0.2, random_state=42)

# Baseline model
model_base = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, verbose=False)
model_base.fit(X_train_base, y_train_base)
pred_base = model_base.predict(X_valid_base)
f1_base = f1_score(y_valid_base, pred_base)
print(f"Baseline F1: {f1_base:.4f}")

# =============== Engineered Dataset ===============
engineered_df = df.copy()
engineered_df['sex'] = engineered_df['sex'].map({'male': 0, 'female': 1})
engineered_df['embarked'] = engineered_df['embarked'].map({'S': 0, 'C': 1, 'Q': 2})

# Feature Engineering
engineered_df['family_size'] = engineered_df['sibsp'] + engineered_df['parch'] + 1
engineered_df['is_alone'] = (engineered_df['family_size'] == 1).astype(int)
engineered_df['age_bin'] = pd.cut(engineered_df['age'], bins=[0, 12, 18, 35, 50, 80], labels=[0,1,2,3,4]).astype(int)

# Scale numeric features
scaler = StandardScaler()
engineered_df[['age', 'fare', 'family_size']] = scaler.fit_transform(engineered_df[['age', 'fare', 'family_size']])

# Drop columns we don't need (optional)
X_eng = engineered_df.drop(columns=[target])
X_train_eng, X_valid_eng, y_train_eng, y_valid_eng = train_test_split(X_eng, y, test_size=0.2, random_state=42)

# Engineered model
model_eng = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, verbose=False)
model_eng.fit(X_train_eng, y_train_eng)
pred_eng = model_eng.predict(X_valid_eng)
f1_eng = f1_score(y_valid_eng, pred_eng)
print(f"Engineered F1: {f1_eng:.4f}")

# Comparison
improvement = (f1_eng - f1_base) * 100
print(f"✅ Feature Engineering Improved F1 by {improvement:.2f}%")
