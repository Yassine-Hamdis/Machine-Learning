import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.datasets import make_classification
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np


# Create synthetic dataset
X, y = make_classification(n_samples=10000, n_features=20, n_informative=10, 
                           n_redundant=5, n_clusters_per_class=2, 
                           weights=[0.99, 0.01], random_state=42)

# Convert to DataFrame
df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
df['target'] = y

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(df.drop('target', axis=1), df['target'], 
                                                    test_size=0.2, random_state=42, stratify=y)



# Calculate scale_pos_weight
scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
print("scale_pos_weight:", scale_pos_weight)

# Train XGBoost
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

params = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'eta': 0.1,
    'max_depth': 6,
    'scale_pos_weight': scale_pos_weight
}

xgb_model = xgb.train(params, dtrain, num_boost_round=300)
y_pred_xgb = (xgb_model.predict(dtest) > 0.5).astype(int)

# Metrics
print("\n=== XGBoost (scale_pos_weight) Performance ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_xgb):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_xgb):.4f}")
print(f"F1-score: {f1_score(y_test, y_pred_xgb):.4f}")


print("=======================================================================")
################### Applying SMOTE for balancing the dataset ###################

# Apply SMOTE on training set
from imblearn.over_sampling import SMOTE
from collections import Counter


smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)


scale_pos_weightt = (len(y_train_res) - sum(y_train_res)) / sum(y_train_res)
print("After SMOTE scale_pos_weight:", scale_pos_weightt)
paramss = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'eta': 0.1,
    'max_depth': 6
    # NO scale_pos_weight after SMOTE!
}


print("After SMOTE:", Counter(y_train_res))

# Train XGBoost on balanced data
dtrain_res = xgb.DMatrix(X_train_res, label=y_train_res)
xgb_smote = xgb.train(paramss, dtrain_res, num_boost_round=300)

# Predict
y_pred_xgb_smote = (xgb_smote.predict(dtest) > 0.5).astype(int)

# Metrics
print("\n=== XGBoost + SMOTE Performance ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred_xgb_smote):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_xgb_smote):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_xgb_smote):.4f}")
print(f"F1-score: {f1_score(y_test, y_pred_xgb_smote):.4f}")
