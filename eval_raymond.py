#choice 1
# from sklearn.datasets import load_breast_cancer
# data = load_breast_cancer(as_frame=True)
# X, y = data.data, data.target

import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score  # or any metric you choose
from sklearn.datasets import load_breast_cancer   # or whichever dataset

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Load data
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

# 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

# Model
model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
model.fit(X_train, y_train)

# Test score
y_pred_proba = model.predict_proba(X_test)[:, 1]
test_score = roc_auc_score(y_test, y_pred_proba)

# CV
kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = cross_val_score(model, X_train, y_train, cv=kfold, scoring="roc_auc")

print(f"Test Score: {test_score:.4f}")
print(f"CV Mean: {cv_scores.mean():.4f}")
print(f"CV Std: {cv_scores.std():.4f}")
print("Fold scores:", cv_scores)