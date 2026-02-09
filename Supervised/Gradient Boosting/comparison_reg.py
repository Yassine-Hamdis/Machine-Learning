import time
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

# 1. Load dataset
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. XGBoost
start = time.time()
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)
xgb_params = {'objective': 'reg:squarederror', 'max_depth': 6, 'eta': 0.1, 'eval_metric': 'rmse'}
xgb_model = xgb.train(xgb_params, dtrain, num_boost_round=200)
xgb_pred = xgb_model.predict(dtest)
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
xgb_time = time.time() - start

# 3. LightGBM
start = time.time()
lgb_train = lgb.Dataset(X_train, y_train)
lgb_eval = lgb.Dataset(X_test, y_test, reference=lgb_train)
lgb_params = {'objective': 'regression', 'metric': 'rmse', 'num_leaves': 31, 'learning_rate': 0.1}
lgb_model = lgb.train(lgb_params, lgb_train, num_boost_round=200, valid_sets=lgb_eval)
lgb_pred = lgb_model.predict(X_test)
lgb_rmse = np.sqrt(mean_squared_error(y_test, lgb_pred))
lgb_time = time.time() - start

# 4. CatBoost
start = time.time()
cat_model = CatBoostRegressor(iterations=200, depth=6, learning_rate=0.1, loss_function='RMSE', verbose=False)
cat_model.fit(X_train, y_train)
cat_pred = cat_model.predict(X_test)
cat_rmse = np.sqrt(mean_squared_error(y_test, cat_pred))
cat_time = time.time() - start

# 5. Results
results = pd.DataFrame({
    'Model': ['XGBoost', 'LightGBM', 'CatBoost'],
    'RMSE': [xgb_rmse, lgb_rmse, cat_rmse],
    'Time (s)': [xgb_time, lgb_time, cat_time]
})

print(results)
