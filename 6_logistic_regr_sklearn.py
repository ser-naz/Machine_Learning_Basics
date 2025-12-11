import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

"""
Customer Churn Prediction using Logistic Regression

The code handles data preprocessing by scaling numeric features and one-hot encoding categorical features, splits the 
data into training and test sets, tunes hyperparameters with GridSearchCV, trains the model, evaluates its performance 
using accuracy, confusion matrix, and classification metrics, and supports predictions for both single and multiple 
new customers.
"""

# Original data
data = {
    "Customer ID": [
        "C-101", "C-102", "C-103", "C-104", "C-105", "C-106", "C-107", "C-108", "C-109", "C-110",
        "C-111", "C-112", "C-113", "C-114", "C-115", "C-116", "C-117", "C-118", "C-119", "C-120",
        "C-121", "C-122", "C-123", "C-124", "C-125", "C-126", "C-127", "C-128", "C-129", "C-130",
        "C-131", "C-132", "C-133", "C-134", "C-135", "C-136", "C-137", "C-138", "C-139", "C-140"
    ],
    "Tenure Months": [
        5, 15, 19, 25, 40, 60, 12, 30, 75, 18,
        35, 4, 55, 16, 65, 10, 22, 3, 48, 17,
        8, 62, 11, 45, 14, 38, 70, 19, 29, 6,
        50, 2, 33, 58, 17, 24, 65, 10, 42, 13
    ],
    "Monthly Charges": [
        55.00, 72.50, 80.00, 45.90, 60.25, 100.00, 48.75, 50.00, 95.00, 70.00,
        55.50, 59.99, 88.00, 77.00, 90.00, 65.50, 40.00, 52.00, 85.00, 78.50,
        68.00, 41.50, 75.25, 52.00, 61.75, 89.90, 35.00, 74.00, 49.50, 79.50,
        92.00, 56.50, 83.00, 44.40, 63.25, 55.00, 105.00, 71.00, 60.00, 58.75
    ],
    "Contract Type": [
        "Month-to-month", "Month-to-month", "Month-to-month", "One year", "Two year",
        "Two year", "Month-to-month", "One year", "Two year", "Month-to-month",
        "One year", "Month-to-month", "Two year", "Month-to-month", "Two year",
        "Month-to-month", "One year", "Month-to-month", "Two year", "Month-to-month",
        "Month-to-month", "Two year", "Month-to-month", "One year", "Month-to-month",
        "Two year", "Two year", "Month-to-month", "One year", "Month-to-month",
        "Two year", "Month-to-month", "One year", "Two year", "Month-to-month",
        "One year", "Two year", "Month-to-month", "One year", "Month-to-month"
    ],
    "Support Calls": [
        3, 4, 5, 1, 0, 1, 2, 0, 0, 3,
        1, 4, 1, 3, 0, 2, 0, 5, 1, 4,
        4, 0, 3, 1, 2, 0, 1, 5, 0, 4,
        1, 5, 2, 0, 3, 1, 0, 4, 1, 2
    ],
    "Online Security": [
        "No", "No", "No", "Yes", "Yes", "Yes", "No", "Yes", "Yes", "No",
        "Yes", "No", "Yes", "No", "Yes", "No", "Yes", "No", "Yes", "No",
        "No", "Yes", "No", "Yes", "No", "Yes", "Yes", "No", "Yes", "No",
        "Yes", "No", "Yes", "Yes", "No", "Yes", "Yes", "No", "Yes", "No"
    ],
    "Payment Method": [
        "Electronic Check", "Electronic Check", "Electronic Check", "Credit Card", "Bank Transfer",
        "Bank Transfer", "Electronic Check", "Credit Card", "Bank Transfer", "Electronic Check",
        "Bank Transfer", "Electronic Check", "Credit Card", "Electronic Check", "Bank Transfer",
        "Electronic Check", "Bank Transfer", "Electronic Check", "Credit Card", "Electronic Check",
        "Electronic Check", "Bank Transfer", "Electronic Check", "Credit Card", "Electronic Check",
        "Bank Transfer", "Credit Card", "Electronic Check", "Bank Transfer", "Electronic Check",
        "Credit Card", "Electronic Check", "Bank Transfer", "Credit Card", "Electronic Check",
        "Credit Card", "Bank Transfer", "Electronic Check", "Bank Transfer", "Electronic Check"
    ],
    "Churn": [
        1, 0, 1, 0, 0, 0, 1, 0, 0, 1,
        0, 1, 0, 1, 0, 0, 0, 1, 0, 1,
        1, 0, 1, 0, 1, 0, 0, 1, 0, 0,
        1, 1, 1, 0, 1, 0, 0, 1, 0, 1
    ]
}

# Create data frame
df = pd.DataFrame(data)

# ----------------------------------------------------------------------------------------------------------------------
# Data Preparation
# Drop identifier column
df = df.drop(columns=['Customer ID'])

# Define Features and Target
X = df.drop(columns=['Churn'])
y = df['Churn']

# Identify categorical and numeric features
categorical_features = X.select_dtypes(include=['object']).columns.tolist()
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Preprocessor: One-hot encode categorical + scale numerics
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features), # Scale numeric features
        ("cat", OneHotEncoder(drop='first', sparse_output=False), categorical_features) # Encode categorical
    ])

# ----------------------------------------------------------------------------------------------------------------------
# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------------------------------------------------------------------------
# Create Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, solver='saga'))
])

# Hyperparameter grid (multiple logistic regression variants)
param_grid = [
    # L2 penalty (default)
    {"clf": [LogisticRegression(penalty='l2', solver='saga', max_iter=10000)],
     "clf__C": [0.01, 0.1, 1, 10]},

    # L1 penalty
    {"clf": [LogisticRegression(penalty='l1', solver='saga', max_iter=10000)],
     "clf__C": [0.01, 0.1, 1, 10]},

    # ElasticNet penalty
    {"clf": [LogisticRegression(penalty='elasticnet', solver='saga', max_iter=10000)],
     "clf__C": [0.01, 0.1, 1, 10],
     "clf__l1_ratio": [0.0, 0.5, 1.0]}]

# GridSearchCV
# Performs cross-validated hyperparameter tuning.
# Searches over combinations of regularization types (penalty) and strengths (C) to find the best model.
# Uses 5-fold cross-validation by default.
# Optimizes the model based on a scoring metric.
grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="accuracy",
    cv=5, # cross-validation folds
    verbose=1, # controls the amount of logging output during the grid search
    n_jobs=-1, # shows how many CPU cores to use for parallel processing
    error_score=np.nan)

# error_score=np.nan → Tells GridSearchCV what to do if a particular combination of parameters fails during fitting.
# Here, it will assign NaN to the score for that candidate instead of stopping the entire search. This is useful when
# some parameter combinations may be invalid

# ----------------------------------------------------------------------------------------------------------------------
# Train the model
grid.fit(X_train, y_train)

print("\nBest Parameters:", grid.best_params_)
print(f"Best CV Accuracy: {grid.best_score_:.2f}")

# Output:
# Fitting 5 folds for each of 20 candidates, totalling 100 fits
#
# Best Parameters: {'clf': LogisticRegression(max_iter=10000, solver='saga'), 'clf__C': 0.1}
# Best CV Accuracy: 0.88

best_model = grid.best_estimator_

# ----------------------------------------------------------------------------------------------------------------------
# Evaluate performance on training set
y_train_pred = best_model.predict(X_train)
train_acc = accuracy_score(y_train, y_train_pred)

print("\nTraining Performance")
print(f"Accuracy: {train_acc:.2f}")
print("Confusion Matrix:\n", confusion_matrix(y_train, y_train_pred))
print("Classification Report:\n", classification_report(y_train, y_train_pred))

# Model evaluation in classification involves checking how well the model predicts each class.
# Accuracy tells us the overall proportion of correct predictions.
# The confusion matrix breaks this down into true positives, true negatives, false positives, and false negatives,
# showing exactly where the model is making mistakes. The classification report provides more detailed metrics for each
# class, including precision (how many predicted positives are actually correct), recall (how many actual positives were
# correctly identified), and F1-score (a balance between precision and recall), along with the number of samples in each
# class. Together, these metrics give a complete picture of the model’s performance and highlight strengths and
# weaknesses, especially in cases where classes are imbalanced.


# Confusion Matrix:
#  [[15  2]
#  [ 2 13]]

# TN = 15 → correctly predicted non-churn customers
# FP = 2 → predicted churn but actually non-churn
# FN = 2 → predicted non-churn but actually churn
# TP = 13 → correctly predicted churn customers
#
# Out of all non-churn customers, 15 were correctly identified, while 2 were misclassified as churn.
# Out of all churn customers, 13 were correctly predicted, while 2 were missed.
# This shows the model is performing fairly well with a balanced prediction between the two classes.


# Output:
# Training Performance
# Accuracy: 0.88
# Confusion Matrix:
#  [[15  2]
#  [ 2 13]]
# Classification Report:
#                precision    recall  f1-score   support
#
#            0       0.88      0.88      0.88        17
#            1       0.87      0.87      0.87        15
#
#     accuracy                           0.88        32
#    macro avg       0.87      0.87      0.87        32
# weighted avg       0.88      0.88      0.88        32

# ----------------------------------------------------------------------------------------------------------------------
# Evaluate performance on test set
y_test_pred = best_model.predict(X_test)
test_acc = accuracy_score(y_test, y_test_pred)

print("\nTest Performance")
print(f"Accuracy: {test_acc:.2f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_test_pred))
print("Classification Report:\n", classification_report(y_test, y_test_pred))

# Output:
# Test Performance
# Accuracy: 0.88
# Confusion Matrix:
#  [[4 1]
#  [0 3]]
# Classification Report:
#                precision    recall  f1-score   support
#
#            0       1.00      0.80      0.89         5
#            1       0.75      1.00      0.86         3
#
#     accuracy                           0.88         8
#    macro avg       0.88      0.90      0.87         8
# weighted avg       0.91      0.88      0.88         8

# ----------------------------------------------------------------------------------------------------------------------
# Single customer prediction
# Create new customer DataFrame
new_customer = pd.DataFrame([[12, 70.0, 'Month-to-month', 1, 'Yes', 'Credit Card']],
                            columns=['Tenure Months', 'Monthly Charges', 'Contract Type',
                                     'Support Calls', 'Online Security', 'Payment Method'])

# Predict using the pipeline (no manual encoding or scaling)
predicted_churn = best_model.predict(new_customer)[0]
predicted_prob = best_model.predict_proba(new_customer)[0, 1]

print(f"\nSingle Customer Predicted Churn: {predicted_churn} (Probability: {predicted_prob:.2f})")

# Output:
# Single Customer Predicted Churn: 0 (Probability: 0.43)

# ----------------------------------------------------------------------------------------------------------------------
# Multiple customer prediction
df_new = pd.DataFrame({
    'Tenure Months': [3, 25, 48],
    'Monthly Charges': [120.0, 55.0, 80.0],
    'Contract Type': ['Month-to-month', 'One year', 'Two year'],
    'Support Calls': [2, 1, 0],
    'Online Security': ['No', 'Yes', 'Yes'],
    'Payment Method': ['Credit Card', 'Bank Transfer', 'Electronic Check']
})

# Pass through the same pipeline
df_new['Predicted Churn'] = best_model.predict(df_new)
df_new['Churn Probability'] = best_model.predict_proba(df_new)[:, 1].round(2)

print("\nPredictions for Multiple Customers:")
print(df_new)

# Output:
# Predictions for Multiple Customers:
#    Tenure Months  Monthly Charges   Contract Type  Support Calls Online Security    Payment Method  Predicted Churn  Churn Probability
# 0              3            120.0  Month-to-month              2              No       Credit Card                1               0.60
# 1             25             55.0        One year              1             Yes     Bank Transfer                0               0.35
# 2             48             80.0        Two year              0             Yes  Electronic Check                0               0.29