import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

"""
LOGIC -- Decision Tree Classifier 
The decision tree predicts customer churn by repeatedly splitting the dataset based on the feature that best separates 
the classes, aiming for the “purest” nodes where most samples belong to a single class. In this example, the tree 
starts with Online Security as the root node, because splitting customers based on whether they have online security 
produces the largest reduction in impurity (Gini or entropy). Customers with Yes for online security tend to stay, so 
that branch leans toward Churn = 0, while No leads to more churners (Churn = 1). Each branch then becomes a decision 
node where the tree examines the next most informative feature: for the Yes branch, Tenure Months helps separate 
short-tenure churners from longer-tenure stayers; for the No branch, Contract Type distinguishes high-risk 
month-to-month customers from safer two-year contracts. This process continues until nodes reach a stopping condition 
(e.g., all samples in a node belong to one class, the tree reaches a maximum depth, or nodes are too small), creating 
a series of if-then rules that classify new customers based on their features.


Churn Prediction using a Decision Tree Classifier
This module demonstrates customer churn prediction using a Decision Tree Classifier in Python with scikit-learn. 
The goal is to predict whether a customer will leave (churn) or stay 
(1 → leave, 0 → stay) based on features such as tenure, monthly charges, contract type, support calls, online security, 
and payment method. The dataset contains both numeric and categorical features, which are preprocessed before modeling.

The first step is data preparation: the identifier column (Customer ID) is removed, 
features (X) and the target (y) are defined, and the dataset is split into training and test sets. A preprocessing step 
is built using a ColumnTransformer that applies two transformations: StandardScaler to numeric features and 
OneHotEncoder to categorical features. While Decision Trees do not require feature scaling, the scaler is included to 
keep the pipeline flexible and ready for other models. The ColumnTransformer ensures that both numeric scaling and 
categorical encoding happen automatically and consistently during training, testing, and prediction.

A Pipeline is then created to chain preprocessing and model training. The pipeline ensures that the same transformations 
are applied consistently to the training, test, and new data. The DecisionTreeClassifier is used as the model, with the 
Gini impurity criterion to choose splits and a fixed random state for reproducibility.

To optimize the model, a GridSearchCV is used to tune hyperparameters such as max_depth (controls tree depth), 
min_samples_split (minimum samples required to split a node), and min_samples_leaf (minimum samples per leaf). 
These hyperparameters control the balance between overfitting and underfitting, ensuring the tree generalizes well to 
unseen data. Accuracy is used as the scoring metric since this is a classification problem.

After training, the model is evaluated on both training and test sets using accuracy, confusion matrix, and 
classification reports, giving a clear picture of performance, precision, recall, and F1-score. The module also 
demonstrates predicting churn for a single customer and for multiple customers at once.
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

df = pd.DataFrame(data)

# ----------------------------------------------------------------------------------------------------------------------
# Data Preparation
df = df.drop(columns=['Customer ID'])
X = df.drop(columns=['Churn'])
y = df['Churn']

# Identify categorical and numeric features
categorical_features = X.select_dtypes(include=['object']).columns.tolist()
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Preprocessor: One-hot encode categorical + scale numeric features (optional for trees)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop='first', sparse_output=False), categorical_features)
    ])

# ----------------------------------------------------------------------------------------------------------------------
# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------------------------------------------------------------------------
# Create Pipeline
# The pipeline is a scikit-learn Pipeline object that chains multiple steps together, allowing you to fit, transform,
# and predict in a single, consistent workflow. The first step, named "preprocessor", uses the ColumnTransformer defined
# earlier to scale numeric features with StandardScaler (optional for Decision Trees) and one-hot encode categorical
# features with OneHotEncoder. This ensures that all preprocessing is automatically applied whenever
# .fit() or .predict() is called. The second step, named "dt", is the DecisionTreeClassifier model itself,
# which uses the Gini impurity (criterion='gini') to determine splits and a fixed random_state=42 to guarantee
# reproducible results. The Decision Tree is trained only after the preprocessing step has transformed the features,
# making the pipeline a complete, end-to-end workflow for classification.
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("dt", DecisionTreeClassifier(criterion='gini', random_state=42))
])


# Hyperparameter grid - Python dictionary that specifies the hyperparameters that will be tested in GridSearchCV.

# The hyperparameter grid for a Decision Tree consists of max_depth, min_samples_split, and min_samples_leaf, each
# controlling different aspects of the tree’s complexity and generalization. The max_depth parameter determines the
# maximum height of the tree, where None allows the tree to grow without limit until leaves are pure, and values
# like 5, 10, or 15 constrain the depth. Limiting depth helps prevent overfitting, while very shallow trees may
# underfit by missing important patterns. The min_samples_split parameter sets the minimum number of samples required
# to split an internal node. Smaller values, such as 2, allow more granular splits and deeper trees, increasing the risk
# of overfitting, whereas larger values, like 5 or 10, create simpler trees that generalize better.
# Finally, min_samples_leaf specifies the minimum number of samples that a leaf node must contain.
# A value of 1 permits very specific leaves, potentially capturing noise, while values of 2 or 4 ensure that leaves
# have enough samples to reduce noise and improve the tree’s stability. Together, these parameters control how the tree
# grows and help balance memorization of training data against generalization to new data.
param_grid = {
    'dt__max_depth': [None, 5, 10, 15],
    'dt__min_samples_split': [2, 5, 10],
    'dt__min_samples_leaf': [1, 2, 4]
}

# GridSearch for best parameters
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    scoring='accuracy',  # Correct for classification
    verbose=1
)

# Train the model
grid_search.fit(X_train, y_train)
best_params = grid_search.best_params_
best_model = grid_search.best_estimator_

# ----------------------------------------------------------------------------------------------------------------------
# Evaluation function for classification
def evaluate_classification(y_true, y_pred, dataset):
    acc = accuracy_score(y_true, y_pred)
    print(f"{dataset} Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("Classification Report:")
    print(classification_report(y_true, y_pred))
    print("-" * 50)

# Predictions
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

# Evaluate
evaluate_classification(y_train, y_train_pred, "Train")
evaluate_classification(y_test, y_test_pred, "Test")

print(f"\nBest Hyperparameters: {best_params}")

# Output:
# Fitting 5 folds for each of 36 candidates, totalling 180 fits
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
# Best Hyperparameters: {'dt__max_depth': None, 'dt__min_samples_leaf': 1, 'dt__min_samples_split': 10}

# ----------------------------------------------------------------------------------------------------------------------
# Predict for a new customer
new_customer = pd.DataFrame([
    [12, 65.5, "Month-to-month", 2, "Yes", "Credit Card"]
], columns=X.columns)

predicted_churn = best_model.predict(new_customer)[0]
if predicted_churn == 1:
    print(f'\nPredicted Churn for single customer: {predicted_churn} -> leave (churn)')
else:
    print(f'\nPredicted Churn for single customer: {predicted_churn} -> stay')

# ----------------------------------------------------------------------------------------------------------------------
# Predict for multiple customers
new_customers = pd.DataFrame([
    [12, 65.5, "Month-to-month", 2, "Yes", "Credit Card"],
    [24, 80.0, "Two year", 1, "No", "Bank Transfer"],
    [6, 55.0, "Month-to-month", 3, "Yes", "Electronic Check"]
], columns=X.columns)

predicted_churns = best_model.predict(new_customers)

# Loop over each prediction
print('\nPredicted Churn for multiple customers:')
for i, pred in enumerate(predicted_churns, start=1):
    status = "leave (churn)" if pred == 1 else "stay"
    print(f"{pred} → {status} (customer {i})")


# Output:
# Predicted Churn for single customer: 1 -> leave (churn)
#
# Predicted Churn for multiple customers:
# 1 → leave (churn) (customer 1)
# 0 → stay (customer 2)
# 1 → leave (churn) (customer 3)

