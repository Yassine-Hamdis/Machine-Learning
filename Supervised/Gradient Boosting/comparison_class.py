import time
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

# load dataset
titanic = sns.load_dataset('titanic')

# select features and target
features = ['pclass', 'sex', 'age', 'fare', 'sibsp', 'parch', 'embarked']
target = 'survived'

# Preprocess
df = titanic[features + [target]].dropna()
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
df['embarked'] = df['embarked'].map({'S': 0, 'C': 1, 'Q': 2})

X = df[features]
y = df[target]

# split data
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

# 2. XGBoost
start = time.time()
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)
xgb_params = {'objective': 'binary:logistic', 'eval_metric': 'logloss', 'eta': 0.1, 'max_depth': 4}
xgb_model = xgb.train(xgb_params, dtrain, num_boost_round=200)
xgb_pred = (xgb_model.predict(dtest) > 0.5).astype(int)
xgb_acc = accuracy_score(y_test, xgb_pred)
xgb_f1 = f1_score(y_test, xgb_pred)
xgb_time = time.time() - start

# 3. LightGBM
start = time.time()
lgb_train = lgb.Dataset(X_train, y_train)
lgb_eval = lgb.Dataset(X_test, y_test, reference=lgb_train)
lgb_params = {'objective': 'binary', 'metric': 'binary_error', 'num_leaves': 31, 'learning_rate': 0.1}
lgb_model = lgb.train(lgb_params, lgb_train, num_boost_round=200, valid_sets=lgb_eval)
lgb_pred = (lgb_model.predict(X_test) > 0.5).astype(int)
lgb_acc = accuracy_score(y_test, lgb_pred)
lgb_f1 = f1_score(y_test, lgb_pred)
lgb_time = time.time() - start

# 4. CatBoost
start = time.time()
cat_model = CatBoostClassifier(iterations=200, depth=4, learning_rate=0.1, loss_function='Logloss', verbose=False)
cat_model.fit(X_train, y_train)
cat_pred = cat_model.predict(X_test)
cat_acc = accuracy_score(y_test, cat_pred)
cat_f1 = f1_score(y_test, cat_pred)
cat_time = time.time() - start

# 5. Results
results = pd.DataFrame({
    'Model': ['XGBoost', 'LightGBM', 'CatBoost'],
    'Accuracy': [xgb_acc, lgb_acc, cat_acc],
    'F1-score': [xgb_f1, lgb_f1, cat_f1],
    'Time (s)': [xgb_time, lgb_time, cat_time]
})

print(results)


# Feature importance
import matplotlib.pyplot as plt
xgb.plot_importance(xgb_model, importance_type='weight', title='XGBoost Feature Importance', xlabel='F score', ylabel='Features')
lgb.plot_importance(lgb_model, importance_type='split', title='LightGBM Feature Importance', xlabel='F score', ylabel='Features')
cat_model.get_feature_importance(prettified=True).plot(kind='bar', title='CatBoost Feature Importance', xlabel='Features', ylabel='Importance')
plt.show()
