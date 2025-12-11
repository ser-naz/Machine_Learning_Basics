import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

"""
This module predicts used car prices using a Polynomial Ridge Regression pipeline. 
It covers the full machine learning workflow: preprocessing numeric and categorical features, generating polynomial 
features to capture non-linear relationships, scaling, and fitting a Ridge regression model with L2 regularization. 
Hyperparameters like polynomial degree and regularization strength are optimized using GridSearchCV with 
cross-validation. The module evaluates model performance with metrics such as MAE, MSE, RMSE, and R², and supports 
predictions for single or multiple new cars.
"""

# Original data
data = {
    'Original Price': [
        40000, 35000, 30000, 45000, 48000, 42000, 29000, 35000, 48000, 42000,
        36000, 55000, 43000, 30000, 50000, 47000, 37000, 42000, 46000, 44000,
        32000, 37000, 49000, 31000, 52000, 34000, 56000, 38000, 43000, 38000,
        41000, 55000, 46000, 48000, 30000, 36000, 44000, 47000, 42000, 51000,
        40000, 46000, 43000, 35000, 51000, 34000, 45000, 49000, 30000, 42000,
        41000, 37000, 44000, 42000, 38000, 35000, 40000, 47000, 53000, 39000,
        46000, 50000, 53000, 48000, 34000, 45000, 36000, 52000, 40000, 44000,
        49000, 37000, 42000, 48000, 50000, 45000, 42000, 48000, 50000, 42000,
        40000, 38000, 45000, 36000, 47000, 48000, 49000, 42000, 40000, 55000
    ],
    'Mileage': [
        78000, 85000, 65000, 120000, 90000, 110000, 50000, 95000, 100000, 80000,
        70000, 90000, 130000, 85000, 120000, 95000, 70000, 105000, 80000, 110000,
        95000, 95000, 120000, 120000, 100000, 85000, 100000, 80000, 90000, 110000,
        70000, 95000, 130000, 95000, 65000, 85000, 90000, 80000, 100000, 95000,
        120000, 95000, 95000, 105000, 90000, 80000, 90000, 120000, 80000, 120000,
        85000, 85000, 80000, 90000, 70000, 85000, 110000, 95000, 100000, 95000,
        90000, 120000, 70000, 110000, 105000, 80000, 110000, 95000, 110000, 100000,
        90000, 100000, 105000, 95000, 110000, 70000, 90000, 95000, 70000, 105000,
        80000, 95000, 110000, 90000, 95000, 120000, 90000, 105000, 110000, 55000
    ],
    'Age': [
        7, 8, 6, 10, 5, 9, 5, 8, 9, 6,
        6, 7, 10, 8, 9, 8, 6, 9, 6, 9,
        8, 8, 9, 8, 8, 6, 9, 8, 7, 7,
        7, 7, 8, 8, 8, 6, 6, 8, 7, 9,
        8, 8, 7, 8, 6, 7, 8, 9, 9, 9,
        8, 8, 9, 8, 7, 6, 7, 6, 7, 9,
        9, 9, 8, 7, 9, 7, 9, 8, 8, 8,
        6, 9, 9, 7, 6, 7, 7, 8, 8, 8,
        9, 8, 9, 9, 8, 8, 9, 7, 8, 4
    ],
    'Owners': [
        2, 3, 2, 3, 1, 2, 1, 3, 2, 1,
        2, 2, 3, 1, 3, 2, 2, 1, 3, 2,
        1, 3, 3, 2, 1, 2, 3, 2, 2, 1,
        3, 1, 2, 2, 1, 2, 3, 1, 3, 2,
        2, 2, 1, 3, 1, 3, 2, 2, 2, 1,
        2, 1, 1, 3, 2, 1, 3, 3, 2, 2,
        3, 1, 2, 2, 3, 3, 2, 2, 3, 1,
        1, 2, 2, 2, 3, 2, 3, 1, 3, 1,
        2, 1, 1, 3, 2, 3, 2, 1, 3, 2
    ],
    'Accidents': [
        0, 1, 0, 2, 0, 1, 0, 1, 0, 0,
        0, 1, 0, 1, 2, 1, 0, 0, 0, 1,
        0, 0, 1, 0, 1, 1, 0, 1, 0, 2,
        0, 1, 0, 0, 1, 1, 0, 0, 0, 1,
        2, 0, 1, 0, 0, 0, 2, 1, 1, 1,
        1, 1, 1, 2, 0, 0, 0, 0, 0, 0,
        1, 1, 0, 0, 2, 1, 1, 0, 1, 0,
        0, 2, 0, 1, 2, 1, 0, 0, 1, 1,
        1, 1, 1, 1, 1, 0, 0, 1, 0, 1
    ],
    # Fuel type is a categorical variable (string) so I will convert it using One-Hot-Encoding later
    'Fuel_Type': ['Hybrid', 'Gas', 'Gas', 'Diesel', 'Electric', 'Gas', 'Gas', 'Gas', 'Diesel', 'Hybrid', 'Hybrid',
                  'Hybrid', 'Gas', 'Gas', 'Diesel', 'Gas', 'Hybrid', 'Gas', 'Hybrid', 'Gas', 'Gas', 'Gas', 'Diesel',
                  'Gas', 'Diesel', 'Gas', 'Diesel', 'Gas', 'Hybrid', 'Gas', 'Hybrid', 'Hybrid', 'Diesel', 'Gas', 'Gas',
                  'Hybrid', 'Hybrid', 'Gas', 'Hybrid', 'Gas', 'Gas', 'Gas', 'Hybrid', 'Gas', 'Hybrid', 'Gas', 'Gas',
                  'Diesel', 'Gas', 'Gas', 'Gas', 'Gas', 'Gas', 'Gas', 'Hybrid', 'Hybrid', 'Gas', 'Hybrid', 'Diesel',
                  'Gas', 'Gas', 'Diesel', 'Gas', 'Diesel', 'Gas', 'Hybrid', 'Gas', 'Gas', 'Gas', 'Gas', 'Hybrid', 'Gas',
                  'Gas', 'Hybrid', 'Diesel', 'Hybrid', 'Hybrid', 'Gas', 'Gas', 'Gas', 'Gas', 'Gas', 'Diesel', 'Gas',
                  'Gas', 'Diesel', 'Gas', 'Gas', 'Gas', 'Electric'
    ],
    'Used Price': [
        25250, 15350, 19400, 17500, 27650, 16900, 19150, 14050, 23200, 24700,
        20450, 28150, 16500, 11950, 17900, 20950, 21300, 19550, 27100, 18200,
        14400, 18400, 21800, 9900, 25600, 16350, 27600, 17100, 24000, 12000,
        23300, 30550, 18200, 25200, 15200, 17050, 25100, 25100, 21100, 25650,
        10400, 22500, 21150, 14350, 28900, 16800, 18300, 20800, 11500, 17000,
        19150, 17250, 21500, 17400, 21400, 19750, 17700, 25650, 27800, 17350,
        21400, 21500, 31300, 22200, 8950, 22600, 11800, 27250, 14700, 22400,
        29100, 13000, 19450, 23250, 19500, 24800, 22700, 25000, 27700, 20300,
        17700, 15950, 18400, 13300, 21050, 21400, 24200, 19650, 16200, 30950
    ]
}

# Convert dictionary into a pandas DataFrame
df = pd.DataFrame(data)

# ----------------------------------------------------------------------------------------------------------------------
# One-hot encode Fuel_Type — this converts text categories into numeric columns
# drop_first=True prevents multicollinearity (avoids redundant dummy columns)
df_encoded = pd.get_dummies(df, columns=['Fuel_Type'], drop_first=True, dtype=int)

# ----------------------------------------------------------------------------------------------------------------------
# X = features (everything except the thing I want to predict)
X = df_encoded.drop(columns=['Used Price'])

# y = target variable (the value I want the model to predict)
y = df_encoded['Used Price']

# ----------------------------------------------------------------------------------------------------------------------
# Split my data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------------------------------------------------------------------------
# Create pipeline
# Pipeline allows to chain multiple steps together (like poly → scaling → model)

# Ridge Regression is a type of linear regression that adds a penalty to the size of the coefficients (weights)
# to prevent overfitting. Ridge adds a regularization term to the model’s loss function.
# It discourages the model from assigning very large values to the coefficients.
# Ridge keeps the coefficients smaller and more stable, making predictions more reliable on unseen data.
# When to use Ridge: Use Ridge regression when you have many correlated numeric features or a complex model that
# risks overfitting, as it stabilizes coefficients and improves generalization.
# When not to use Ridge: Avoid Ridge for small, simple datasets or when you need feature selection, because it doesn’t
# set coefficients to zero and may be unnecessary for low-noise data.

pipeline = Pipeline([
    ("poly", PolynomialFeatures(include_bias=False)),  # degree 1–5 later
    ("scaler", StandardScaler()),                     # scales all features
    ("reg", Ridge()) # Ridge regression is linear regression with L2 regularization

])
# --------------------------------------------------------------------------------------
# Different types of linear regression models can be used in the pipeline instead of Ridge:
# 1. LinearRegression       → Ordinary least-squares regression, simple and fast.
# 2. Ridge                  → Linear regression with L2 regularization, reduces overfitting.
# 3. Lasso                  → Linear regression with L1 regularization, performs feature selection.
# 4. ElasticNet             → Combines L1 + L2 regularization, good for correlated features.
# 5. BayesianRidge          → Bayesian linear regression, automatically estimates regularization.
# 6. HuberRegressor         → Robust linear regression, reduces impact of outliers.

# To try a different regression model, simply replace:
# ("reg", Ridge())
# with chosen model: ("reg", Lasso()), ("reg", LinearRegression()), ("reg", BayesianRidge())

# --------------------------------------------------------------------------------------
# Hyperparameter grid
# Polynomial features let the model bend the line into a curve by adding powers of the features
# poly__degree → try polynomial degrees 1 to 5

# reg__alpha → regularization strength values to test
param_grid = {
    "poly__degree": range(1, 6),
    "reg__alpha": [0.01, 0.1, 1.0]}

# GridSearchCV helps me automatically find the best hyperparameters
# GridSearchCV tries every combination of parameters
# scoring="r2" means choose the combination with best R² score

# cv=5 → Uses 5-fold cross-validation (CV), a technique to evaluate how well the model generalizes to unseen data.
# The training data is split into 5 folds; 5 times, using 4 folds for training and one fold for validation.
# The results are averaged to provide a more reliable estimate of model performance.

# GridSearchCV is hyperparameter search tool
grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="r2",
    cv=5,
    verbose=1) # Controls how much information GridSearchCV prints during training

# ----------------------------------------------------------------------------------------------------------------------
# Fit the GridSearch model → this trains many models and picks the best one
grid.fit(X_train, y_train)

print("\nBest Parameters:", grid.best_params_)   # Print the best parameters found
print(f"Best CV R²: {grid.best_score_:.2f}")     # Best cross-validation R²

# Output:
# Fitting 5 folds for each of 15 candidates, totalling 75 fits
# Best Parameters: {'poly__degree': 1, 'reg__alpha': 1.0}
# Best CV R²: 0.92

# Extract the best model after GridSearch
best_model = grid.best_estimator_

# ----------------------------------------------------------------------------------------------------------------------
# Make predictions on training data
y_train_pred = best_model.predict(X_train)

# Calculate regression metrics for training set
mae_train = mean_absolute_error(y_train, y_train_pred)
mse_train = mean_squared_error(y_train, y_train_pred)
rmse_train = np.sqrt(mse_train)
r2_train = r2_score(y_train, y_train_pred) * 100

# Display training performance metrics
print("\nTraining Performance")
print(f"MAE: {mae_train:.2f}, MSE: {mse_train:.2f}, RMSE: {rmse_train:.2f}, R²: %{r2_train:.2f}")

# Output:
# Training Performance
# MAE: 694.22, MSE: 778595.00, RMSE: 882.38, R²: %96.81

# ----------------------------------------------------------------------------------------------------------------------
# Predict on the TEST SET
y_test_pred = best_model.predict(X_test)

# Evaluate test predictions
mae = mean_absolute_error(y_test, y_test_pred)
mse = mean_squared_error(y_test, y_test_pred)
rmse = np.sqrt(mse)
r2_test = r2_score(y_test, y_test_pred) * 100

print("\nTest Performance")
print(f"MAE: {mae:.2f}, MSE: {mse:.2f}, RMSE: {rmse:.2f}, R²: %{r2_test:.2f}")

# Output:
# Test Performance
# MAE: 1145.60, MSE: 2051603.14, RMSE: 1432.34, R²: %92.15

# ----------------------------------------------------------------------------------------------------------------------
# Single car prediction
# Create a DataFrame for a single new car
new_car = pd.DataFrame([[45000, 95000, 5, 1, 0, 'Gas']],
                       columns=['Original Price','Mileage','Age','Owners','Accidents','Fuel_Type'])

# One-hot encode the new car’s fuel type
new_car_encoded = pd.get_dummies(new_car, columns=['Fuel_Type'], drop_first=True, dtype=int)

# Ensure the new car's columns match the training data exactly
new_car_encoded = new_car_encoded.reindex(columns=X.columns, fill_value=0)

# Predict price using trained model
predicted_price = best_model.predict(new_car_encoded)[0]

print(f"\nSingle Car Predicted Price: ${predicted_price:.2f}")

# Output:
# Single Car Predicted Price: $24379.35

# ----------------------------------------------------------------------------------------------------------------------
# Multiple car prediction
# Create lists of new car data
original_price_new = [50000, 45000, 42000, 35000, 31000, 33000]
mileage_new = [75000, 100000, 110000, 54000, 35000, 103000]
age_new = [8, 10, 12, 5, 3, 8]
owners_new = [1, 2, 2, 1, 1, 2]
accidents_new = [0, 1, 2, 1, 0, 0]
fuel_type_new = ['Gas', 'Diesel', 'Hybrid', 'Electric', 'Gas', 'Diesel']

# Combine into new DataFrame
df_new = pd.DataFrame({
    'Original Price': original_price_new,
    'Mileage': mileage_new,
    'Age': age_new,
    'Owners': owners_new,
    'Accidents': accidents_new,
    'Fuel_Type': fuel_type_new})

# ----------------------------------------------------------------------------------------------------------------------
# One-hot encode fuel type for new cars
df_new_encoded = pd.get_dummies(df_new, columns=['Fuel_Type'], drop_first=True, dtype=int)

# Ensure same columns as training set (missing dummy columns get value 0)
df_new_encoded = df_new_encoded.reindex(columns=X.columns, fill_value=0)

# ----------------------------------------------------------------------------------------------------------------------
# Predict used prices for multiple cars
predicted_prices = best_model.predict(df_new_encoded).round(2)

# Add predictions back to DataFrame
df_new['Predicted Price'] = predicted_prices

print("\nPredictions for Multiple Cars:")
print(df_new)

# Output:
# Predictions for Multiple Cars:
#    Original Price  Mileage  Age  Owners  Accidents Fuel_Type  Predicted Price
# 0           50000    75000    8       1          0       Gas         28518.45
# 1           45000   100000   10       2          1    Diesel         19250.40
# 2           42000   110000   12       2          2    Hybrid         14326.82
# 3           35000    54000    5       1          1  Electric         18167.78
# 4           31000    35000    3       1          0       Gas         22937.80
# 5           33000   103000    8       2          0    Diesel         13924.09

