import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from xgboost import XGBRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from math import sqrt
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

"""
Car Price Prediction using Stacking Ensemble

This module demonstrates how to predict car prices using a Stacking Ensemble, which combines multiple models
(Random Forest, XGBoost, Neural Network) to improve predictive performance. 

It uses a synthetic dataset containing car features (Mileage, Age, Owners, Accidents) and the target variable (Price). 
The module includes preprocessing, model training, evaluation, and new predictions (single and multiple cars).

Stacking Ensemble works by:
- Training several base models on the same dataset.
- Combining their predictions with a final estimator (meta-model), which learns how to best combine base predictions.
- Provides robust and accurate predictions by leveraging strengths of multiple models.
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

df = pd.DataFrame({'Mileage': mileage, 'Age': age, 'Owners': owners, 'Accidents': accidents, 'Price': price})

# ----------------------------------------------------------------------------------------------------------------------
# Features and Target
X = df[['Mileage', 'Age', 'Owners', 'Accidents']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------------------------------------------------------------------------
# Base models
rf_model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
xgb_model = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)
nn_model = MLPRegressor(hidden_layer_sizes=(100,), activation='relu', solver='adam',
                        max_iter=2000, random_state=42)

# Stacking model
stacking_model = StackingRegressor(
    estimators=[('rf', rf_model), ('xgb', xgb_model), ('nn', nn_model)],
    final_estimator=RandomForestRegressor(n_estimators=100, random_state=42)
)

# Pipeline with scaler
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('stack', stacking_model)
])

# Fit the model
pipeline.fit(X_train, y_train)

# ----------------------------------------------------------------------------------------------------------------------
# Evaluation function
def evaluate(y_true, y_pred, dataset):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"{dataset} Performance:")
    print(f"MAE: {mae:.2f}, MSE: {mse:.2f}, RMSE: {rmse:.2f}, R²: {r2:.4f}\n")

# Predictions
y_train_pred = pipeline.predict(X_train)
y_test_pred = pipeline.predict(X_test)

evaluate(y_train, y_train_pred, "Train")
evaluate(y_test, y_test_pred, "Test")

# ----------------------------------------------------------------------------------------------------------------------
# Predict a single car
single_car = pd.DataFrame([[120000, 10, 2, 1]], columns=['Mileage', 'Age', 'Owners', 'Accidents'])
pred_single = pipeline.predict(single_car)[0]
print(f"Predicted Price for single car: ${pred_single:.2f}")

# ----------------------------------------------------------------------------------------------------------------------
# Predict multiple cars
multiple_cars = pd.DataFrame([
    [120000, 10, 2, 1],
    [50000, 3, 1, 0],
    [220000, 15, 4, 3]
], columns=['Mileage', 'Age', 'Owners', 'Accidents'])

pred_multiple = pipeline.predict(multiple_cars)

print("\nPredicted Price multiple cars:" )
for i, price in enumerate(pred_multiple, 1):
    print(f"Predicted Price for car {i}: ${price:.2f}")

# Output:
# MAE: 1193.96, MSE: 2517375.55, RMSE: 1586.62, R²: 0.9316
#
# Test Performance:
# MAE: 1982.58, MSE: 5877699.32, RMSE: 2424.40, R²: 0.8443
#
# Predicted Price for single car: $10060.20
#
# Predicted Price multiple cars:
# Predicted Price for car 1: $10060.20
# Predicted Price for car 2: $24394.84
# Predicted Price for car 3: $2449.57