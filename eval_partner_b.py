"""
Partner B: Stratified CV Strategy
Author: Drashti Patel
Dataset: Breast Cancer Wisconsin (#1)
Metric: ROC-AUC
"""

import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from dataset import X, y  # Load shared dataset

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# 80/20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# Scale features to improve convergence
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize model
model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
model.fit(X_train_scaled, y_train)

# Evaluate on test set
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
test_score = roc_auc_score(y_test, y_pred_proba)

# 5-Fold Stratified CV on training set
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="roc_auc")

# Print results
print(f"Test Score: {test_score:.4f}")
print(f"CV Mean: {cv_scores.mean():.4f}")
print(f"CV Std: {cv_scores.std():.4f}")
print("Fold scores:", cv_scores)