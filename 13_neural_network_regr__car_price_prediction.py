import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

"""
Car Price Prediction using Neural Network Regression

This module demonstrates how to predict car prices using a feedforward Neural Network (MLP), 
a flexible model that can approximate complex non-linear relationships between features and the target. 
It uses a synthetic dataset containing car features (Mileage, Age, Owners, Accidents) and the target variable (Price). 
The module includes preprocessing, model training, hyperparameter tuning, evaluation, and new predictions.

Neural Network Regression works by:
- Passing input features through multiple layers of interconnected neurons.
- Each neuron applies a linear transformation followed by a non-linear activation function.
- The network learns by adjusting weights to minimize a loss function using backpropagation and gradient descent.
- The depth (number of layers) and width (neurons per layer) control the model's capacity to capture complex patterns.
- Regularization techniques such as L2 penalty (alpha) and early stopping help prevent overfitting.
"""

# Generate synthetic data
np.random.seed(42)
num_samples = 500
mileage = np.random.randint(5000, 250000, num_samples)
age = np.random.randint(1, 20, num_samples)
owners = np.random.randint(1, 5, num_samples)
accidents = np.random.randint(0, 4, num_samples)
price = 30000 - (mileage * 0.05) - (age * 800) - (owners * 1000) - (accidents * 2000)
price += np.random.normal(0, 2000, num_samples)
price = np.maximum(price, 1500)

df = pd.DataFrame({
    'Mileage': mileage,
    'Age': age,
    'Owners': owners,
    'Accidents': accidents,
    'Price': price
})

# ----------------------------------------------------------------------------------------------------------------------
# Features and Target
X = df[['Mileage', 'Age', 'Owners', 'Accidents']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------------------------------------------------------------------------
# Pipeline: scale features and train
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('mlp', MLPRegressor(random_state=42, max_iter=10000, early_stopping=True, n_iter_no_change=30))
])

param_grid = {
    'mlp__hidden_layer_sizes': [(50,), (100,), (100, 50)],
    'mlp__activation': ['relu', 'tanh'],
    'mlp__solver': ['adam'],
    'mlp__alpha': [0.0001, 0.001],
    'mlp__learning_rate_init': [0.0005, 0.001]  # smaller learning rate for stable convergence
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    scoring='neg_mean_squared_error',
    verbose=1
)

# Train model
grid_search.fit(X_train, y_train)
best_params = grid_search.best_params_
best_model = grid_search.best_estimator_

# ----------------------------------------------------------------------------------------------------------------------
# Evaluate performance
def evaluate(y_true, y_pred, dataset):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"{dataset} Performance:")
    print(f"MAE: {mae:.2f}, MSE: {mse:.2f}, RMSE: {rmse:.2f}, R²: {r2:.4f}\n")


y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

evaluate(y_train, y_train_pred, "Train")
evaluate(y_test, y_test_pred, "Test")

print(f"Best Hyperparameters: {best_params}")

# ----------------------------------------------------------------------------------------------------------------------
# Predict a new sample
new_car = pd.DataFrame([[120000, 10, 2, 1]], columns=['Mileage', 'Age', 'Owners', 'Accidents'])
predicted_price = best_model.predict(new_car)[0]
print(f"\nPredicted Price for the new car: ${predicted_price:.2f}")

# ----------------------------------------------------------------------------------------------------------------------
# Predict multiple new samples
new_cars = pd.DataFrame([
    [120000, 10, 2, 1],
    [50000, 3, 1, 0],
    [180000, 15, 3, 2]
], columns=['Mileage', 'Age', 'Owners', 'Accidents'])

predicted_prices = best_model.predict(new_cars)

print("\nPredicted Price multiple cars:" )
for i, price in enumerate(predicted_prices, start=1):
    print(f"Predicted Price for car {i}: ${price:.2f}")


# Output:
# Fitting 5 folds for each of 24 candidates, totalling 120 fits
# Train Performance:
# MAE: 1645.10, MSE: 4342719.81, RMSE: 2083.92, R²: 0.8820
#
# Test Performance:
# MAE: 1859.59, MSE: 5454666.59, RMSE: 2335.52, R²: 0.8555
#
# Best Hyperparameters: {'mlp__activation': 'relu', 'mlp__alpha': 0.001, 'mlp__hidden_layer_sizes': (100, 50),
#                        'mlp__learning_rate_init': 0.001, 'mlp__solver': 'adam'}
#
# Predicted Price for the new car: $10829.57
#
# Predicted Price multiple cars:
# Predicted Price for car 1: $10829.57
# Predicted Price for car 2: $24709.18
# Predicted Price for car 3: $1400.02
