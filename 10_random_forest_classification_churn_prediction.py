import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

"""
LOGIC -- Random forest = many decision trees combined.
Each tree sees slightly different data and features, creating diversity.
Predictions are aggregated, making the model more stable and accurate.
Still interpretable to an extent via feature importance, though not as simple as a single decision tree.

A Random Forest predicts customer churn by combining the predictions of many individual decision trees, each built on 
a random subset of the data and a random subset of features. Unlike a single decision tree, which can overfit or rely 
heavily on the most dominant features, a random forest reduces overfitting and increases predictive accuracy by 
averaging across multiple diverse trees.
- Creating the Forest
The algorithm generates multiple decision trees.
Each tree is trained on a bootstrap sample (random sample with replacement) of the dataset.
At each split in a tree, only a random subset of features is considered.
This randomness ensures that trees are different from one another, even though they are trained on the same dataset.
- Splitting and Tree Growth
Each individual tree in the forest grows like a standard decision tree: it splits nodes based on the feature that best 
reduces impurity (Gini or entropy).
However, because only a subset of features is considered at each split, some trees may pick different features as their 
root or top splits.
For example:
One tree may use Online Security as the root.
Another tree may use Contract Type or Tenure Months.
This diversity helps capture different patterns in the data.
- Making Predictions
Once all trees are trained, the forest predicts churn for new customers by aggregating the predictions of all trees:
Classification: majority vote among trees (more trees say Churn = 1 → predict churn).
Regression: average of tree outputs.


Churn Prediction using a Random Forest Classifier
This module demonstrates customer churn prediction using a Random Forest Classifier in Python with scikit-learn.
The goal is to predict whether a customer will leave (1 → churn) or stay (0 → not churn) based on features such as
tenure, monthly charges, contract type, support calls, online security, and payment method.

Data Preparation:
- The 'Customer ID' column is removed.
- Features (X) and the target (y) are extracted.
- The dataset is split into training and test sets.
- A preprocessing pipeline is created using a ColumnTransformer:
  - StandardScaler is applied to numeric features (not required for trees but included for flexibility).
  - OneHotEncoder is applied to categorical features.

A RandomForestClassifier is used as the model. Random Forests reduce overfitting by training many decision trees and 
aggregating their predictions.

Hyperparameter optimization:
- GridSearchCV tunes n_estimators, max_depth, min_samples_split, and min_samples_leaf
  to improve model generalization.
- Accuracy is used as the scoring metric.

The module evaluates model performance on both training and test sets and demonstrates predictions for single and
multiple customers.
"""

# Dataset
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

df = pd.DataFrame(data)

# ----------------------------------------------------------------------------------------------------------------------
# Data Preparation
df = df.drop(columns=['Customer ID'])
X = df.drop(columns=['Churn'])
y = df['Churn']

# Identify categorical and numeric features
categorical_features = X.select_dtypes(include=['object']).columns.tolist()
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop='first', sparse_output=False), categorical_features)
    ])

# ----------------------------------------------------------------------------------------------------------------------
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------------------------------------------------------------------------
# Random Forest Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("rf", RandomForestClassifier(random_state=42))
])

# Hyperparameter grid
param_grid = {
    "rf__n_estimators": [100, 200, 300],
    "rf__max_depth": [None, 5, 10, 15],
    "rf__min_samples_split": [2, 5, 10],
    "rf__min_samples_leaf": [1, 2, 4]
}

# Grid Search
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    scoring='accuracy',
    verbose=1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
best_params = grid_search.best_params_

# ----------------------------------------------------------------------------------------------------------------------
# Evaluation
def evaluate_classification(y_true, y_pred, dataset_name):
    print(f"\n{dataset_name} Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("Classification Report:")
    print(classification_report(y_true, y_pred))

y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

evaluate_classification(y_train, y_train_pred, "Train")
evaluate_classification(y_test, y_test_pred, "Test")

print(f"\nBest Hyperparameters: {best_params}")

# ----------------------------------------------------------------------------------------------------------------------
# Predict single customer
new_customer = pd.DataFrame([
    [12, 65.5, "Month-to-month", 2, "Yes", "Credit Card"]
], columns=X.columns)

pred = best_model.predict(new_customer)[0]

print("\nSingle Customer Prediction:")
print(f"{pred} → {'leave (churn)' if pred == 1 else 'stay'}")

# ----------------------------------------------------------------------------------------------------------------------
# Predict multiple customers
new_customers = pd.DataFrame([
    [12, 65.5, "Month-to-month", 2, "Yes", "Credit Card"],
    [24, 80.0, "Two year", 1, "No", "Bank Transfer"],
    [6, 55.0, "Month-to-month", 3, "Yes", "Electronic Check"]
], columns=X.columns)

mult_preds = best_model.predict(new_customers)

print("\nMultiple Customer Predictions:")
for i, p in enumerate(mult_preds, start=1):
    print(f"{p} → {'leave (churn)' if p == 1 else 'stay'} (customer {i})")


# Output:
# Fitting 5 folds for each of 108 candidates, totalling 540 fits
#
# Train Accuracy: 0.9062
# Confusion Matrix:
# [[15  2]
#  [ 1 14]]
# Classification Report:
#               precision    recall  f1-score   support
#
#            0       0.94      0.88      0.91        17
#            1       0.88      0.93      0.90        15
#
#     accuracy                           0.91        32
#    macro avg       0.91      0.91      0.91        32
# weighted avg       0.91      0.91      0.91        32
#
#
# Test Accuracy: 0.8750
# Confusion Matrix:
# [[4 1]
#  [0 3]]
# Classification Report:
#               precision    recall  f1-score   support
#
#            0       1.00      0.80      0.89         5
#            1       0.75      1.00      0.86         3
#
#     accuracy                           0.88         8
#    macro avg       0.88      0.90      0.87         8
# weighted avg       0.91      0.88      0.88         8
#
#
# Best Hyperparameters: {'rf__max_depth': None, 'rf__min_samples_leaf': 1, 'rf__min_samples_split': 5, 'rf__n_estimators': 100}
#
# Single Customer Prediction:
# 1 → leave (churn)
#
# Multiple Customer Predictions:
# 1 → leave (churn) (customer 1)
# 0 → stay (customer 2)
# 1 → leave (churn) (customer 3)
