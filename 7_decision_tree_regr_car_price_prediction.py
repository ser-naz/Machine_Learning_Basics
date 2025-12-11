import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

"""
Car Price Prediction using Decision Tree Regression

This module demonstrates how to predict car prices using Decision Tree Regression, a simple yet powerful 
non-linear model that splits the feature space into regions based on feature thresholds. 
It uses a synthetic dataset containing car features (Mileage, Age, Owners, Accidents) and the target variable (Price). 
The module includes preprocessing, model training, hyperparameter tuning, evaluation, and new predictions.

Decision Tree Regression works by:
1. Starting with the full dataset and selecting a feature and threshold that best splits the data into two subsets 
   to reduce prediction error.
2. Recursively repeating the splitting process on each subset to create a tree structure of decision nodes and leaves.
3. Each leaf node predicts a constant value (average of the target values in that region).
4. The tree grows until a stopping condition is met (max depth, minimum samples per split/leaf, etc.).

Decision trees are intuitive and handle non-linear relationships well. 
They can overfit easily if too deep, so hyperparameters like max_depth, min_samples_split, 
and min_samples_leaf are tuned to improve generalization. 

In short, the model partitions the feature space into regions and predicts car prices based on learned patterns 
from the training data, providing interpretable and efficient predictions.
"""

# Generate synthetic car dataset
np.random.seed(42)
num_samples = 500

mileage = np.random.randint(5000, 250000, num_samples)
age = np.random.randint(1, 20, num_samples)
owners = np.random.randint(1, 5, num_samples)
accidents = np.random.randint(0, 4, num_samples)

price = 30000 - (mileage * 0.05) - (age * 800) - (owners * 1000) - (accidents * 2000)
price += np.random.normal(0, 2000, num_samples)
price = np.maximum(price, 1500)

df = pd.DataFrame({'Mileage': mileage, 'Age': age, 'Owners': owners, 'Accidents': accidents, 'Price': price})

# ----------------------------------------------------------------------------------------------------------------------
# Features and Target
X = df[['Mileage', 'Age', 'Owners', 'Accidents']]
y = df['Price']

# ----------------------------------------------------------------------------------------------------------------------
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------------------------------------------------------------------------
# Pipeline: scale features and train Decision Tree
pipeline = Pipeline([
    ('scaler', StandardScaler()),               # Scale numeric features
    ('dt', DecisionTreeRegressor(random_state=42))  # Decision Tree Regressor
])

# Hyperparameter grid
param_grid = {
    'dt__max_depth': [None, 5, 10, 15],       # Maximum depth of tree
    'dt__min_samples_split': [2, 5, 10],      # Minimum samples to split a node
    'dt__min_samples_leaf': [1, 2, 4]         # Minimum samples at leaf node
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    scoring='neg_mean_squared_error',
    verbose=1
)

# Train the model
grid_search.fit(X_train, y_train)
best_params = grid_search.best_params_
best_model = grid_search.best_estimator_

# ----------------------------------------------------------------------------------------------------------------------
# Evaluation function for regression
def evaluate(y_true, y_pred, dataset):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"{dataset} Performance:")
    print(f"MAE: {mae:.2f}, MSE: {mse:.2f}, RMSE: {rmse:.2f}, R²: {r2:.4f}\n")

# Predictions and evaluation
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

evaluate(y_train, y_train_pred, "Train")
evaluate(y_test, y_test_pred, "Test")

print(f"Best Hyperparameters: {best_params}")

# ----------------------------------------------------------------------------------------------------------------------
# Predict a new car price
new_car = pd.DataFrame([[120000, 10, 2, 1]], columns=['Mileage', 'Age', 'Owners', 'Accidents'])
predicted_price = best_model.predict(new_car)[0]
print(f"Predicted Price for the new car: ${predicted_price:.2f}")


# Output:
# Fitting 5 folds for each of 36 candidates, totalling 180 fits
# Train Performance:
# MAE: 1365.45, MSE: 3206262.59, RMSE: 1790.60, R²: 0.9129
#
# Test Performance:
# MAE: 2107.21, MSE: 7027925.41, RMSE: 2651.02, R²: 0.8138
#
# Best Hyperparameters: {'dt__max_depth': None, 'dt__min_samples_leaf': 4, 'dt__min_samples_split': 10}
# Predicted Price for the new car: $8929.19

# ----------------------------------------------------------------------------------------------------------------------
# Predict multiple new samples
new_cars = pd.DataFrame([
    [120000, 10, 2, 1],
    [50000, 3, 1, 0],
    [180000, 15, 3, 2]
], columns=['Mileage', 'Age', 'Owners', 'Accidents'])

predicted_prices = best_model.predict(new_cars)

print("\nPredicted Price multiple cars:")
for i, price in enumerate(predicted_prices, start=1):
    print(f"Predicted Price for car {i}: ${price:.2f}")

# Output:
# Predicted Price multiple cars:
# Predicted Price for car 1: $8929.19
# Predicted Price for car 2: $24262.26
# Predicted Price for car 3: $2682.30
