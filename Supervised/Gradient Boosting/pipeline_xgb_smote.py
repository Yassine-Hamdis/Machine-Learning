from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
import pandas as pd

# Load your dataset
df = pd.read_csv("creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# STEP 1: Split before SMOTE
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# STEP 2: Build pipeline (SMOTE is applied to training data only)
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42,  k_neighbors=1)),
    ("classifier", XGBClassifier(scale_pos_weight=1, use_label_encoder=False, eval_metric="logloss"))
])

# STEP 3: Fit pipeline on training data
pipeline.fit(X_train, y_train)

# STEP 4: Evaluate on test data
y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))
