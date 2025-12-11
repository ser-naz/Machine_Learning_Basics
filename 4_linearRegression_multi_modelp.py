import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet,
    BayesianRidge, HuberRegressor)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

"""
This module predicts used car prices using polynomial regression pipelines with multiple regression models.
It includes preprocessing, scaling, polynomial features, and hyperparameter tuning via GridSearchCV.
Eight regression models are supported: LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge,
HuberRegressor.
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
    'Fuel_Type': [
        'Hybrid', 'Gas', 'Gas', 'Diesel', 'Electric', 'Gas', 'Gas', 'Gas', 'Diesel', 'Hybrid',
        'Hybrid', 'Hybrid', 'Gas', 'Gas', 'Diesel', 'Gas', 'Hybrid', 'Gas', 'Hybrid', 'Gas',
        'Gas', 'Gas', 'Diesel', 'Gas', 'Diesel', 'Gas', 'Diesel', 'Gas', 'Hybrid', 'Gas',
        'Hybrid', 'Hybrid', 'Diesel', 'Gas', 'Gas', 'Hybrid', 'Hybrid', 'Gas', 'Hybrid', 'Gas',
        'Gas', 'Gas', 'Hybrid', 'Gas', 'Hybrid', 'Gas', 'Gas', 'Diesel', 'Gas', 'Gas',
        'Gas', 'Gas', 'Gas', 'Gas', 'Hybrid', 'Hybrid', 'Gas', 'Hybrid', 'Diesel', 'Gas',
        'Gas', 'Diesel', 'Gas', 'Diesel', 'Gas', 'Hybrid', 'Gas', 'Gas', 'Gas', 'Gas',
        'Hybrid', 'Gas', 'Gas', 'Hybrid', 'Diesel', 'Hybrid', 'Hybrid', 'Gas', 'Gas', 'Gas',
        'Gas', 'Gas', 'Diesel', 'Gas', 'Gas', 'Diesel', 'Gas', 'Gas', 'Gas', 'Electric'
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

df = pd.DataFrame(data)

# ----------------------------------------------------------------------------------------------------------------------
# One-hot encode Fuel_Type
df_encoded = pd.get_dummies(df, columns=['Fuel_Type'], drop_first=True, dtype=int)

# ----------------------------------------------------------------------------------------------------------------------
# Features and target
X = df_encoded.drop(columns=['Used Price'])
y = df_encoded['Used Price']

# ----------------------------------------------------------------------------------------------------------------------
# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------------------------------------------------------------------------
# Create pipeline: polynomial → scaling → regression
pipeline = Pipeline([
    ("poly", PolynomialFeatures(include_bias=False)),
    ("scaler", StandardScaler()),
    ("reg", HuberRegressor())
])


# Hyperparameter grid for multiple regressors
# Different types of linear regression models can be used in the pipeline instead of Ridge:
# 1. LinearRegression       → Ordinary least-squares regression, simple and fast.
# 2. Ridge                  → Linear regression with L2 regularization, reduces overfitting.
# 3. Lasso                  → Linear regression with L1 regularization, performs feature selection.
# 4. ElasticNet             → Combines L1 + L2 regularization, good for correlated features.
# 5. BayesianRidge          → Bayesian linear regression, automatically estimates regularization.
# 6. HuberRegressor         → Robust linear regression, reduces impact of outliers.

param_grid = [
    {"reg": [LinearRegression()],
     "poly__degree": range(1, 4)},  # limit degrees to reduce convergence issues

    {"reg": [Ridge(), Lasso(max_iter=10000), ElasticNet(max_iter=10000)],
     "poly__degree": range(1, 4),
     "reg__alpha": [0.1, 1.0, 10.0]},

    {"reg": [HuberRegressor(max_iter=10000, alpha=0.0001)],
     "poly__degree": range(1, 4),
     "reg__epsilon": [1.35, 1.5, 1.75]},

    {"reg": [BayesianRidge()],
     "poly__degree": range(1, 4)}
]

# cv=5 → Uses 5-fold cross-validation (CV), a technique to evaluate how well the model generalizes to unseen data.
# The training data is split into 5 folds; 5 times, using 4 folds for training and one fold for validation.
# The results are averaged to provide a more reliable estimate of model performance.
# GridSearchCV is hyperparameter search tool
grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="r2",
    cv=5,
    verbose=1,
    n_jobs=-1,
    error_score=np.nan
)
# ----------------------------------------------------------------------------------------------------------------------
# Train the model
grid.fit(X_train, y_train)

print("\nBest Parameters:", grid.best_params_)
print(f"Best CV R²: {grid.best_score_:.2f}")

best_model = grid.best_estimator_

# ----------------------------------------------------------------------------------------------------------------------
# Make predictions on training data
y_train_pred = best_model.predict(X_train)
mae_train = mean_absolute_error(y_train, y_train_pred)
mse_train = mean_squared_error(y_train, y_train_pred)
rmse_train = np.sqrt(mse_train)
r2_train = r2_score(y_train, y_train_pred) * 100

print("\nTraining Performance")
print(f"MAE: {mae_train:.2f}, MSE: {mse_train:.2f}, RMSE: {rmse_train:.2f}, R²: %{r2_train:.2f}")

# Make predictions on test data
y_test_pred = best_model.predict(X_test)
mae_test = mean_absolute_error(y_test, y_test_pred)
mse_test = mean_squared_error(y_test, y_test_pred)
rmse_test = np.sqrt(mse_test)
r2_test = r2_score(y_test, y_test_pred) * 100

print("\nTest Performance")
print(f"MAE: {mae_test:.2f}, MSE: {mse_test:.2f}, RMSE: {rmse_test:.2f}, R²: %{r2_test:.2f}")

# ----------------------------------------------------------------------------------------------------------------------
# Single car prediction
new_car = pd.DataFrame([[45000, 95000, 5, 1, 0, 'Gas']],
                       columns=['Original Price','Mileage','Age','Owners','Accidents','Fuel_Type'])
new_car_encoded = pd.get_dummies(new_car, columns=['Fuel_Type'], drop_first=True, dtype=int)
new_car_encoded = new_car_encoded.reindex(columns=X.columns, fill_value=0)
predicted_price = best_model.predict(new_car_encoded)[0]
print(f"\nSingle Car Predicted Price: ${predicted_price:.2f}")

# ----------------------------------------------------------------------------------------------------------------------
# Multiple car prediction
# Create lists of new car data
df_new = pd.DataFrame({
    'Original Price': [50000, 45000, 42000, 35000, 31000, 33000],
    'Mileage': [75000, 100000, 110000, 54000, 35000, 103000],
    'Age': [8, 10, 12, 5, 3, 8],
    'Owners': [1, 2, 2, 1, 1, 2],
    'Accidents': [0, 1, 2, 1, 0, 0],
    'Fuel_Type': ['Gas', 'Diesel', 'Hybrid', 'Electric', 'Gas', 'Diesel']
})
df_new_encoded = pd.get_dummies(df_new, columns=['Fuel_Type'], drop_first=True, dtype=int)
df_new_encoded = df_new_encoded.reindex(columns=X.columns, fill_value=0)
df_new['Predicted Price'] = best_model.predict(df_new_encoded).round(2)
print("\nPredictions for Multiple Cars:")
print(df_new)


# Output:
# Fitting 5 folds for each of 54 candidates, totalling 270 fits
#
# Best Parameters: {'poly__degree': 1, 'reg': HuberRegressor(max_iter=10000), 'reg__epsilon': 1.75}
# Best CV R²: 0.93
#
# Training Performance
# MAE: 673.80, MSE: 780098.65, RMSE: 883.23, R²: %96.81
#
# Test Performance
# MAE: 1153.86, MSE: 2120741.48, RMSE: 1456.28, R²: %91.89
#
# Single Car Predicted Price: $24339.16
#
# Predictions for Multiple Cars:
#    Original Price  Mileage  Age  Owners  Accidents Fuel_Type  Predicted Price
# 0           50000    75000    8       1          0       Gas         28783.94
# 1           45000   100000   10       2          1    Diesel         18966.66
# 2           42000   110000   12       2          2    Hybrid         13957.70
# 3           35000    54000    5       1          1  Electric         17705.56
# 4           31000    35000    3       1          0       Gas         23037.07
# 5           33000   103000    8       2          0    Diesel         13511.15
