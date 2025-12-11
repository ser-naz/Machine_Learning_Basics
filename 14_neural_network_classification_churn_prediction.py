import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

"""
A neural network consists of layers of interconnected nodes called neurons. For classification, the network takes input 
features of a sample — like a customer’s tenure, contract type, or online security status - and passes them through the 
layers. Each neuron receives inputs, multiplies them by weights (which determine the importance of each input), adds 
a bias, and applies a non-linear function called an activation function. This transforms the inputs in a way that allows 
the network to learn complex patterns that simple linear models cannot capture.

The network usually has at least three types of layers: an input layer (where features enter), one or more hidden layers 
(where the computation happens), and an output layer (which produces the classification result). 
In binary classification, the output layer often has a single neuron with a sigmoid activation, giving a value between 
0 and 1 that can be interpreted as the probability of belonging to class 1 (e.g., churn).

During training, the network compares its predictions to the true labels using a loss function (like cross-entropy 
for classification) and adjusts the weights and biases to reduce errors. This adjustment is done via backpropagation, 
which calculates how much each weight contributed to the error, and gradient descent, which updates the weights step by 
step. Over many iterations, the network learns to map input features to the correct class, capturing complex, non-linear 
relationships that simpler models like decision trees or logistic regression might miss.


Churn Prediction using a Neural Network (MLPClassifier)
This module demonstrates customer churn prediction using a Neural Network (MLPClassifier)
in Python with scikit-learn. The goal is to predict whether a customer will leave (churn)
or stay (1 → leave, 0 → stay) based on features such as tenure, monthly charges,
contract type, support calls, online security, and payment method.

The first step is data preparation: the identifier column (Customer ID) is removed,
features (X) and target (y) are defined, and the dataset is split into training and test sets.
A preprocessing step is built using a ColumnTransformer that applies two transformations:
StandardScaler to numeric features and OneHotEncoder to categorical features.

Scaling is essential for Neural Networks because MLPClassifier uses gradient-based optimization,
and unscaled numeric values cause unstable learning. One-hot encoding converts categorical features
into numeric form suitable for neural network inputs.

A Pipeline is created to chain preprocessing and the neural network model. The neural network
is trained after the preprocessing step transforms the features. MLPClassifier is used here,
with adjustable parameters such as hidden_layer_sizes, activation function, solver, and regularization.

To optimize the model, GridSearchCV is used to tune the neural network's hyperparameters.
These include the number of neurons and layers (hidden_layer_sizes), the activation function,
the solver used for optimization, and the L2 regularization strength (alpha). Accuracy is used
as the scoring metric. Grid search ensures that the best-performing neural network configuration
is selected.

Finally, the model is evaluated using accuracy, confusion matrix, and classification reports.
The module also demonstrates predicting churn for a single customer and multiple customers.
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

df = df.drop(columns=['Customer ID'])

X = df.drop(columns=['Churn'])
y = df['Churn']

# Identify categorical & numeric features
categorical_features = X.select_dtypes(include=['object']).columns.tolist()
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Preprocessor: scale numeric + one-hot encode categorical
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop='first', sparse_output=False), categorical_features)
    ])

# ----------------------------------------------------------------------------------------------------------------------
# Split Training and Test Sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------------------------------------------------------------------------
# Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("nn", MLPClassifier(
        max_iter=2000,
        random_state=42
    ))
])

# ----------------------------------------------------------------------------------------------------------------------
# Hyperparameter Grid for Neural Network
param_grid = {
    "nn__hidden_layer_sizes": [(50,), (100,), (50, 50), (100, 50)],
    "nn__activation": ["relu", "tanh"],
    "nn__solver": ["adam", "sgd"],
    "nn__alpha": [0.0001, 0.001, 0.01]
}

# GridSearch for best hyperparameters
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    scoring="accuracy",
    verbose=1
)

grid_search.fit(X_train, y_train)
best_params = grid_search.best_params_
best_model = grid_search.best_estimator_

# ----------------------------------------------------------------------------------------------------------------------
# Evaluation Function
def evaluate_classification(y_true, y_pred, dataset):
    acc = accuracy_score(y_true, y_pred)
    print(f"{dataset} Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("Classification Report:")
    print(classification_report(y_true, y_pred))
    print("-" * 60)

# ----------------------------------------------------------------------------------------------------------------------
# Predictions
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

# Evaluate
evaluate_classification(y_train, y_train_pred, "Train")
evaluate_classification(y_test, y_test_pred, "Test")

print(f"\nBest Hyperparameters: {best_params}")

# ----------------------------------------------------------------------------------------------------------------------
# Predict for a Single Customer
new_customer = pd.DataFrame([
    [12, 65.5, "Month-to-month", 2, "Yes", "Credit Card"]
], columns=X.columns)

predicted_churn = best_model.predict(new_customer)[0]

if predicted_churn == 1:
    print(f"\nPredicted Churn for single customer: {predicted_churn} -> leave (churn)")
else:
    print(f"\nPredicted Churn for single customer: {predicted_churn} -> stay")

# ----------------------------------------------------------------------------------------------------------------------
# Predict for Multiple Customers
new_customers = pd.DataFrame([
    [12, 65.5, "Month-to-month", 2, "Yes", "Credit Card"],
    [24, 80.0, "Two year", 1, "No", "Bank Transfer"],
    [6, 55.0, "Month-to-month", 3, "Yes", "Electronic Check"]
], columns=X.columns)

predicted_churns = best_model.predict(new_customers)

print("\nPredicted Churn for multiple customers:")
for i, pred in enumerate(predicted_churns, start=1):
    status = "leave (churn)" if pred == 1 else "stay"
    print(f"{pred} → {status} (customer {i})")


# Output:
# Fitting 5 folds for each of 48 candidates, totalling 240 fits
# Train Accuracy: 0.8750
# Confusion Matrix:
# [[15  2]
#  [ 2 13]]
# Classification Report:
#               precision    recall  f1-score   support
#
#            0       0.88      0.88      0.88        17
#            1       0.87      0.87      0.87        15
#
#     accuracy                           0.88        32
#    macro avg       0.87      0.87      0.87        32
# weighted avg       0.88      0.88      0.88        32
#
# ------------------------------------------------------------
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
# ------------------------------------------------------------
#
# Best Hyperparameters: {'nn__activation': 'relu', 'nn__alpha': 0.0001, 'nn__hidden_layer_sizes': (50,), 'nn__solver': 'sgd'}
#
# Predicted Churn for single customer: 0 -> stay
#
# Predicted Churn for multiple customers:
# 0 → stay (customer 1)
# 0 → stay (customer 2)
# 1 → leave (churn) (customer 3)
