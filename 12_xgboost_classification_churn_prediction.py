import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from xgboost import XGBClassifier

"""
Random Forest and XGBoost are both ensemble methods that use multiple decision trees, but they differ in how the trees 
are built and combined. Random Forest builds many trees independently using random subsets of data and features, then 
aggregates their predictions through majority vote (classification) or averaging (regression), which reduces overfitting 
and increases robustness. XGBoost, on the other hand, builds trees sequentially, where each new tree focuses on 
correcting the errors of the previous ones using a process called gradient boosting. This makes XGBoost often more 
accurate and able to capture complex patterns, but also more sensitive to overfitting and hyperparameter settings, 
whereas Random Forest is simpler, more robust, and easier to tune.


Churn Prediction using an XGBoost Classifier
This module demonstrates customer churn prediction using an XGBoost Classifier, 
a powerful gradient boosting algorithm known for its accuracy, speed, and ability 
to handle mixed numerical and categorical data after preprocessing. The goal is 
to predict whether a customer will leave (churn = 1) or stay (churn = 0) based on 
features such as tenure, monthly charges, contract type, support calls, online 
security, and payment method.

The preprocessing stage removes the identifier column (Customer ID), defines the 
feature matrix (X) and target vector (y), and splits the dataset into training and 
test subsets. A ColumnTransformer is used to apply StandardScaler to numeric 
features and OneHotEncoder to categorical features. While XGBoost does not require 
feature scaling, it is included to maintain consistency and compatibility with 
other models and pipelines.

The pipeline then combines preprocessing with the XGBClassifier, ensuring that 
all transformations occur automatically during training, evaluation, and prediction. 
Hyperparameter tuning is performed using GridSearchCV to optimize important 
XGBoost settings such as n_estimators (number of boosting rounds), max_depth 
(tree depth), learning_rate (shrinkage), and subsample (row sampling). These 
parameters directly influence model accuracy, complexity, and generalization.

Model performance is evaluated using accuracy, confusion matrix, and classification 
reports for both training and test sets. Finally, the module demonstrates churn 
prediction for a single customer and for multiple new customers, showing how the 
trained XGBoost model can be used in real-world deployment.
"""

# Original Data
data = {
    "Customer ID": [
        "C-101","C-102","C-103","C-104","C-105","C-106","C-107","C-108","C-109","C-110",
        "C-111","C-112","C-113","C-114","C-115","C-116","C-117","C-118","C-119","C-120",
        "C-121","C-122","C-123","C-124","C-125","C-126","C-127","C-128","C-129","C-130",
        "C-131","C-132","C-133","C-134","C-135","C-136","C-137","C-138","C-139","C-140"
    ],
    "Tenure Months": [
        5,15,19,25,40,60,12,30,75,18,35,4,55,16,65,10,22,3,48,17,
        8,62,11,45,14,38,70,19,29,6,50,2,33,58,17,24,65,10,42,13
    ],
    "Monthly Charges": [
        55.00,72.50,80.00,45.90,60.25,100.00,48.75,50.00,95.00,70.00,55.50,59.99,88.00,
        77.00,90.00,65.50,40.00,52.00,85.00,78.50,68.00,41.50,75.25,52.00,61.75,89.90,
        35.00,74.00,49.50,79.50,92.00,56.50,83.00,44.40,63.25,55.00,105.00,71.00,60.00,58.75
    ],
    "Contract Type": [
        "Month-to-month","Month-to-month","Month-to-month","One year","Two year","Two year",
        "Month-to-month","One year","Two year","Month-to-month","One year","Month-to-month",
        "Two year","Month-to-month","Two year","Month-to-month","One year","Month-to-month",
        "Two year","Month-to-month","Month-to-month","Two year","Month-to-month","One year",
        "Month-to-month","Two year","Two year","Month-to-month","One year","Month-to-month",
        "Two year","Month-to-month","One year","Two year","Month-to-month","One year",
        "Two year","Month-to-month","One year","Month-to-month"
    ],
    "Support Calls": [
        3,4,5,1,0,1,2,0,0,3,1,4,1,3,0,2,0,5,1,4,4,0,3,1,2,0,1,5,0,4,1,5,2,0,3,1,0,4,1,2
    ],
    "Online Security": [
        "No","No","No","Yes","Yes","Yes","No","Yes","Yes","No","Yes","No","Yes","No",
        "Yes","No","Yes","No","Yes","No","No","Yes","No","Yes","No","Yes","Yes","No",
        "Yes","No","Yes","No","Yes","Yes","No","Yes","Yes","No","Yes","No"
    ],
    "Payment Method": [
        "Electronic Check","Electronic Check","Electronic Check","Credit Card","Bank Transfer",
        "Bank Transfer","Electronic Check","Credit Card","Bank Transfer","Electronic Check",
        "Bank Transfer","Electronic Check","Credit Card","Electronic Check","Bank Transfer",
        "Electronic Check","Bank Transfer","Electronic Check","Credit Card","Electronic Check",
        "Electronic Check","Bank Transfer","Electronic Check","Credit Card","Electronic Check",
        "Bank Transfer","Credit Card","Electronic Check","Bank Transfer","Electronic Check",
        "Credit Card","Electronic Check","Bank Transfer","Credit Card","Electronic Check",
        "Credit Card","Bank Transfer","Electronic Check","Bank Transfer","Electronic Check"
    ],
    "Churn": [
        1,0,1,0,0,0,1,0,0,1,0,1,0,1,0,0,0,1,0,1,
        1,0,1,0,1,0,0,1,0,0,1,1,1,0,1,0,0,1,0,1
    ]
}

df = pd.DataFrame(data)

# ----------------------------------------------------------------------------------------------------------------------
# Data Preparation
df = df.drop(columns=["Customer ID"])
X = df.drop(columns=["Churn"])
y = df["Churn"]

categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

# Preprocessing: scaling (optional) + one-hot encoding
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_features)
    ]
)

# ----------------------------------------------------------------------------------------------------------------------
# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------------------------------------------------------------------------------------
# XGBoost Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("xgb", XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42
    ))
])

# ----------------------------------------------------------------------------------------------------------------------
# Hyperparameter Grid for XGBoost
param_grid = {
    "xgb__n_estimators": [100, 200, 300],
    "xgb__max_depth": [3, 5, 7],
    "xgb__learning_rate": [0.01, 0.1, 0.2],
    "xgb__subsample": [0.7, 0.9, 1.0]
}

# ----------------------------------------------------------------------------------------------------------------------
# Grid Search
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    scoring="accuracy",
    verbose=1
)

grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

# ----------------------------------------------------------------------------------------------------------------------
# Evaluation Function
def evaluate(y_true, y_pred, dataset):
    print(f"\n{dataset} Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("Classification Report:")
    print(classification_report(y_true, y_pred))
    print("-" * 50)

# Predictions
evaluate(y_train, best_model.predict(X_train), "Train")
evaluate(y_test, best_model.predict(X_test), "Test")

print("\nBest Hyperparameters:", grid_search.best_params_)

# ----------------------------------------------------------------------------------------------------------------------
# Predict for a single customer
new_customer = pd.DataFrame([
    [12, 65.5, "Month-to-month", 2, "Yes", "Credit Card"]
], columns=X.columns)

single_pred = best_model.predict(new_customer)[0]
print("\nSingle Prediction:", "churn" if single_pred == 1 else "stay")

# ----------------------------------------------------------------------------------------------------------------------
# Predict for multiple customers
new_customers = pd.DataFrame([
    [12, 65.5, "Month-to-month", 2, "Yes", "Credit Card"],
    [24, 80.0, "Two year", 1, "No", "Bank Transfer"],
    [6, 55.0, "Month-to-month", 3, "Yes", "Electronic Check"]
], columns=X.columns)

for i, p in enumerate(best_model.predict(new_customers), 1):
    print(f"Customer {i}: {'churn' if p == 1 else 'stay'}")


# Output:
# Fitting 5 folds for each of 81 candidates, totalling 405 fits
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
# --------------------------------------------------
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
# --------------------------------------------------
#
# Best Hyperparameters: {'xgb__learning_rate': 0.01, 'xgb__max_depth': 3, 'xgb__n_estimators': 100, 'xgb__subsample': 0.7}
#
# Single Prediction: churn
# Customer 1: churn
# Customer 2: stay
# Customer 3: churn
