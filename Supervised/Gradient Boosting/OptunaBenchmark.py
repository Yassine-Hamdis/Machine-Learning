import optuna
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import pandas as pd
import seaborn as sns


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
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)

dtrain = xgb.DMatrix(X_train, label=y_train)
dvalid = xgb.DMatrix(X_valid, label=y_valid)

def objective_all(trial):
    model_type = trial.suggest_categorical('model', ['xgboost', 'lightgbm', 'catboost'])
    
    if model_type == 'xgboost':
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'eta': trial.suggest_float('eta', 0.01, 0.3),
            'max_depth': trial.suggest_int('max_depth', 3, 8)
        }
        model = xgb.train(params, dtrain, num_boost_round=200)
        preds = (model.predict(dvalid) > 0.5).astype(int)
    
    elif model_type == 'lightgbm':
        params = {
            'objective': 'binary',
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'num_leaves': trial.suggest_int('num_leaves', 20, 100)
        }
        lgb_train = lgb.Dataset(X_train, y_train)
        model = lgb.train(params, lgb_train, num_boost_round=200)
        preds = (model.predict(X_valid) > 0.5).astype(int)
    
    else:  # catboost
        params = {
            'iterations': 200,
            'depth': trial.suggest_int('depth', 3, 8),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'verbose': False
        }
        model = CatBoostClassifier(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_valid)
    
    return f1_score(y_valid, preds)

study_all = optuna.create_study(direction='maximize')
study_all.optimize(objective_all, n_trials=50)

print("Best Model and Params:", study_all.best_params)

# =========================
# Retrain and Save Best Model
# =========================
import joblib

best_params = study_all.best_params
best_model_type = best_params.pop('model')

# Merge full dataset
X_full = pd.concat([X_train, X_valid])
y_full = pd.concat([y_train, y_valid])

if best_model_type == 'xgboost':
    dfull = xgb.DMatrix(X_full, label=y_full)
    final_model = xgb.train(best_params, dfull, num_boost_round=300)

elif best_model_type == 'lightgbm':
    lgb_train_full = lgb.Dataset(X_full, y_full)
    final_model = lgb.train(best_params, lgb_train_full, num_boost_round=300)

else:  # catboost
    final_model = CatBoostClassifier(**best_params, iterations=300, verbose=False)
    final_model.fit(X_full, y_full)

# Save the model
filename = f"{best_model_type}_best_model.pkl"
joblib.dump(final_model, filename)
print(f"✅ Model saved as {filename}")


# # Load the model
# model = joblib.load(f"{best_model_type}_best_model.pkl")
# if best_model_type == 'xgboost':
#     preds = (model.predict(xgb.DMatrix(X_test)) > 0.5).astype(int)
# elif best_model_type == 'lightgbm':
#     preds = (model.predict(X_test) > 0.5).astype(int)
# else:
#     preds = model.predict(X_test)