import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

"""
Car Price Prediction using XGBoost Regressor

This module demonstrates how to predict car prices using XGBoost regression, a powerful ensemble learning method 
based on gradient boosting. It uses a synthetic dataset containing car features (Mileage, Age, Owners, Accidents) 
and the target variable (Price). The module includes preprocessing, model training, hyperparameter tuning, evaluation, 
and making predictions for new data.

XGBoost is based on gradient boosting, which builds an ensemble of decision trees sequentially. The key steps are:
1. Start with a simple model – usually a single tree that makes initial predictions.
2. Compute the residuals – the difference between the true target values and the model’s predictions.
3. Train a new tree on the residuals – this tree tries to predict the errors of the previous model.
4. Update the model – combine the previous predictions and the new tree’s predictions, often using a learning rate 
   to control the contribution of each tree.
5. Repeat – add more trees sequentially, each correcting the mistakes of the ensemble so far.

XGBoost also incorporates regularization, shrinkage (learning rate), and column/row sampling, which helps prevent 
overfitting and improves generalization. In short, it learns from mistakes step by step, gradually improving 
predictions while keeping the model robust and efficient.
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
# Split features and target
X = df[['Mileage', 'Age', 'Owners', 'Accidents']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------------------------------------------------------------------------
# Define evaluation function
def evaluate(y_true, y_pred, dataset):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"{dataset} Performance:")
    print(f"MAE: {mae:.2f}, MSE: {mse:.2f}, RMSE: {rmse:.2f}, R²: {r2:.4f}\n")

# ----------------------------------------------------------------------------------------------------------------------
# Pipeline: scale features and train XGBoost
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('xgb', xgb.XGBRegressor(objective='reg:squarederror', random_state=42))
])

# Hyperparameter grid for GridSearchCV
param_grid = {
    'xgb__learning_rate': [0.01, 0.05, 0.1],
    'xgb__n_estimators': [100, 200],
    'xgb__max_depth': [3, 6],
    'xgb__subsample': [0.7, 1.0],
    'xgb__colsample_bytree': [0.7, 1.0],
    'xgb__reg_alpha': [0, 0.1]
}

# Grid search with 3-fold CV
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=3,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=2)

# Train the model
grid_search.fit(X_train, y_train)

# Best model and parameters
best_model = grid_search.best_estimator_
# print(f"Best Parameters: {grid_search.best_params_}\n")

# ----------------------------------------------------------------------------------------------------------------------
# Evaluate model
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

evaluate(y_train, y_train_pred, "Training Set")
evaluate(y_test, y_test_pred, "Test Set")

# ----------------------------------------------------------------------------------------------------------------------
# Predict new car price
new_car = pd.DataFrame([[120000, 10, 2, 1]], columns=['Mileage', 'Age', 'Owners', 'Accidents'])
predicted_price = best_model.predict(new_car)[0]
print(f"Predicted Price for the new car: ${predicted_price:.2f}")

# Output:
# Fitting 3 folds for each of 96 candidates, totalling 288 fits
#
# Training Set Performance:
# MAE: 1195.24, MSE: 2355937.61, RMSE: 1534.91, R²: 0.9360
#
# Test Set Performance:
# MAE: 1947.69, MSE: 5945247.72, RMSE: 2438.29, R²: 0.8425
#
# Predicted Price for the new car: $9887.52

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
# Predicted Price multiple cars:
# Predicted Price for car 1: $9887.52
# Predicted Price for car 2: $23748.61
# Predicted Price for car 3: $2920.25