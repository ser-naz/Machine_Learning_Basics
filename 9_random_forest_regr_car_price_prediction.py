import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

"""
Car Price Prediction using Random Forest Regressor

This module demonstrates how to predict car prices using Random Forest regression, an ensemble learning method 
based on decision trees. It uses a synthetic dataset containing car features (Mileage, Age, Owners, Accidents) 
and the target variable (Price). The module includes preprocessing with scaling, model training, hyperparameter tuning, 
evaluation, and making predictions for new data.

Random Forest is an ensemble of decision trees built independently using bootstrapped subsets of the data. 
The key ideas are:
1. Each tree is trained on a random sample of the data and a random subset of features, which increases diversity and 
   reduces overfitting.
2. Predictions are made by averaging the outputs of all individual trees (for regression) or by majority vote 
   (for classification).
3. Hyperparameters such as the number of trees, maximum depth, and minimum samples per split can be tuned to optimize 
   performance.
4. The model is robust to noise and can handle non-linear relationships between features and the target variable.

Random Forest combines many weak learners (trees) into a strong learner, improving accuracy and generalization while 
keeping the model relatively easy to train and interpret.
"""

# Generate synthetic data
np.random.seed(42)  # Set seed for reproducibility
num_samples = 500  # Number of data points to generate

# Generate random data for mileage, age, number of owners, and accidents
mileage = np.random.randint(5000, 250000, num_samples)  # Mileage range from 5,000 to 250,000
age = np.random.randint(1, 20, num_samples)  # Age of the car between 1 and 20 years
owners = np.random.randint(1, 5, num_samples)  # Number of owners between 1 and 5
accidents = np.random.randint(0, 4, num_samples)  # Number of accidents between 0 and 3

# Calculate car price using a formula with a negative relationship with mileage, age, owners, and accidents
price = 30000 - (mileage * 0.05) - (age * 800) - (owners * 1000) - (accidents * 2000)

# Add some noise to the prices to make the dataset more realistic
price += np.random.normal(0, 2000, num_samples)

# Ensure price doesn't go below $1500
price = np.maximum(price, 1500)

# Create a DataFrame from the generated data
df = pd.DataFrame({'Mileage': mileage, 'Age': age, 'Owners': owners, 'Accidents': accidents, 'Price': price})

# ----------------------------------------------------------------------------------------------------------------------
# Define Features and Target
X = df[['Mileage', 'Age', 'Owners', 'Accidents']]  # Features
y = df['Price']  # Target variable

# ----------------------------------------------------------------------------------------------------------------------
# Split data into train and test sets
# Split must be done before scaling to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------------------------------------------------------------------------
# Pipeline: scale features and train Random Forest
pipeline = Pipeline([
    ('scaler', StandardScaler()),        # Scale numeric features
    ('rf', RandomForestRegressor(random_state=42))
])

# Hyperparameter grid for GridSearchCV (note 'rf__' prefix for pipeline)
param_grid = {
    'rf__n_estimators': [100, 200, 300],
    'rf__max_depth': [None, 10, 20, 30],
    'rf__min_samples_split': [2, 5, 10]}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    scoring='neg_mean_squared_error',
    verbose=1)

# Train the model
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

print(f"Predicted Price for the new car: ${predicted_price:.2f}")

# Output:
# Fitting 5 folds for each of 36 candidates, totalling 180 fits
# Train Performance:
# MAE: 921.82, MSE: 1423318.58, RMSE: 1193.03, R²: 0.9613
#
# Test Performance:
# MAE: 1892.21, MSE: 5399060.67, RMSE: 2323.59, R²: 0.8569
#
# Best Hyperparameters: {'rf__max_depth': None, 'rf__min_samples_split': 5, 'rf__n_estimators': 300}
# Predicted Price for the new car: $9225.14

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
# Predicted Price for car 1: $9225.14
# Predicted Price for car 2: $22914.49
# Predicted Price for car 3: $2429.10


