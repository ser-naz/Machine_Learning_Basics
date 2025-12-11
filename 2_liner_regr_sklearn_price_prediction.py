import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

"""
This module demonstrates how to predict used car prices using standard linear regression with scikit-learn. 
It covers the full workflow: loading and exploring data, visualizing relationships between features and target prices, 
preprocessing with one-hot encoding and feature scaling, training a linear regression model, and evaluating performance
using metrics such as MAE, MSE, RMSE, and R². The module also includes functionality to predict prices for new single 
cars and multiple cars, as well as calculating depreciation percentages.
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
# Convert to a pandas DataFrame
df = pd.DataFrame(data)

# ----------------------------------------------------------------------------------------------------------------------
# This code visualizes key relationships in the dataset. The pairplot shows pairwise relationships and distributions
# among numerical features like Original Price, Mileage, Age, Owners, Accidents, and Used Price.
# The histogram and scatter plots reveal the distribution of Used Price and its relationships with Mileage and Age.
# The boxplot compares Used Price across Fuel Types, highlighting differences in medians, variability, and outliers.
# These plots provide a quick exploratory view to understand trends and potential predictors.

sns.pairplot(df[['Original Price', 'Mileage', 'Age', 'Owners', 'Accidents', 'Used Price']])
plt.show()


plt.figure(figsize=(15, 5))

# Plot 1: Histogram of Used Price
plt.subplot(1, 3, 1)
sns.histplot(df['Used Price'], kde=True, bins=10)
plt.title('Distribution of Used Price')
plt.xlabel('Used Price')
plt.ylabel('Frequency')

# Plot 2: Used Price vs. Mileage
plt.subplot(1, 3, 2)
sns.scatterplot(x='Mileage', y='Used Price', data=df)
plt.title('Used Price vs. Mileage')

# Plot 3: Used Price vs. Age
plt.subplot(1, 3, 3)
sns.scatterplot(x='Age', y='Used Price', data=df)
plt.title('Used Price vs. Age')

plt.tight_layout()
plt.show()

# Plot 4: Boxplot of Used Price by Fuel Type
plt.figure(figsize=(8, 6))
sns.boxplot(x='Fuel_Type', y='Used Price', data=df)
plt.title('Used Price by Fuel Type')
plt.xlabel('Fuel Type')
plt.ylabel('Used Price')
plt.show()

# ----------------------------------------------------------------------------------------------------------------------
# Perform One-Hot Encoding on 'Fuel_Type'
df_encoded = pd.get_dummies(df, columns=['Fuel_Type'], drop_first=True, dtype=int) # drop_first avoids multicollinearity

# ----------------------------------------------------------------------------------------------------------------------
# Features (all columns except 'Used Price') 'Original Price', 'Mileage', 'Age', 'Owners', 'Accidents', 'Fuel_Type'
X = df_encoded.drop(columns=['Used Price'])  # Features (all columns except 'Used Price')

y = df_encoded['Used Price']  # Target 'Used Price' (the variable to be predicted)

# ----------------------------------------------------------------------------------------------------------------------
# Split must be done before scaling to avoid data leakage
# Split the data into training 80% and test sets 20%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------------------------------------------------------------------------
# Scale the features using only the training data
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train) # Fit only on training data
X_test_scaled = scaler_X.transform(X_test)  # Use transform only, to avoid data leakage

# Scale the target variable
scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()

# ----------------------------------------------------------------------------------------------------------------------
# Train the model
model = LinearRegression()  # Initialize the linear regression model
model.fit(X_train_scaled, y_train_scaled)  # Train the model using the training data


# Print model parameters (intercept and coefficients)
print(f"Intercept: {model.intercept_}")
feature_names = X.columns
for feature, coef in zip(feature_names, model.coef_):
    print(f"{feature}: {coef:.2f}")

# Output:
# Intercept: -3.1295601523652386e-16
# Original Price: 0.89
# Mileage: -0.39
# Age: -0.10
# Owners: -0.07
# Accidents: -0.26
# Fuel_Type_Electric: -0.07 # disregard
# Fuel_Type_Gas: 0.01 # disregard
# Fuel_Type_Hybrid: 0.07 # disregard

# ----------------------------------------------------------------------------------------------------------------------
# Check performance on the TRAINING SET
y_train_pred_scaled = model.predict(X_train_scaled)  # Predict the target values for the training data

# Inverse transform the predictions and actual values to get them back to original scale
y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled.reshape(-1, 1)).flatten()
y_train_actual = scaler_y.inverse_transform(y_train_scaled.reshape(-1, 1)).flatten()


# Evaluate the performance on the training data using MAE, MSE, RMSE
# Mean Absolute Error is the average of the absolute differences between the predicted and actual values.
# It measures how far off, on average, the model’s predictions are from the true values.
# The smaller the MAE, the better the model's performance.
# MAE gives us a direct measure of how much the predictions are deviating on average from the actual values,
# but it does not emphasize larger errors (since it uses absolute differences).
mae_train = mean_absolute_error(y_train_actual, y_train_pred)

# Mean Squared Error is the average of the squared differences between the predicted and actual values.
# It penalizes larger errors more heavily than MAE because the differences are squared.
# MSE is sensitive to outliers because it squares the errors, larger errors will have a disproportionately large impact.
# It’s useful when you want to penalize large errors more heavily. The smaller the MSE, the better the model.
mse_train = mean_squared_error(y_train_actual, y_train_pred)

# Root Mean Squared Error is the square root of MSE. It brings the metric back to the same units as the target variable,
# which makes it more interpretable compared to MSE.
# RMSE gives us an error metric that has the same units as the target variable, making it easier to understand.
# Like MSE, it punishes larger errors more. It's useful when you need a measure of error in the same units as the data,
# and it provides a clear view of how far off predictions are on average.
rmse_train = np.sqrt(mse_train)


# Calculate R² for the training set
r2_train = r2_score(y_train_actual, y_train_pred)
r2_train = r2_train * 100

# Display the performance on the TRAINING SET
print(f"\nTraining Set Performance:")
print(f"MAE: {mae_train:.2f}, MSE: {mse_train:.2f}, RMSE: {rmse_train:.2f}, R² (Training Set): %{r2_train:.2f}")

# Output:
# Training Set Performance:
# MAE: 681.42, MSE: 770999.26, RMSE: 878.07, R² (Training Set): %96.85

# MAE (681.42): the model’s predictions are off by around $681.42.
# MSE (770999.26): The average squared difference between predicted and actual prices.
# RMSE (878.07): the model’s predictions are off by about $878.07, in the same units as the target (dollars).

# R² as a Performance Scale (from 1 to 100):
# 100%: Perfect model, no errors.
# 80-90%: Excellent model performance.
# 60-80%: Good model performance.
# 40-60%: Fair model performance (you might still want to improve).
# 0-40%: Poor model performance, likely need significant improvements (e.g., better features or a more complex model).

# ----------------------------------------------------------------------------------------------------------------------
# Make predictions for the TEST SET
y_test_pred_scaled = model.predict(X_test_scaled)  # Predict the target values for the test data

# Inverse transform the predictions and actual values for the TEST SET
y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled.reshape(-1, 1)).flatten()

y_test_actual = scaler_y.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()

# Evaluate the model on the test data
mae = mean_absolute_error(y_test_actual, y_test_pred)
mse = mean_squared_error(y_test_actual, y_test_pred)
rmse = np.sqrt(mse)

r2_test = r2_score(y_test_actual, y_test_pred)
r2_test = r2_test * 100

# Display the performance on the TEST SET
print(f"\nTest Set Performance:")
print(f"MAE: {mae:.2f}, MSE: {mse:.2f}, RMSE: {rmse:.2f}, R² (Test Set): %{r2_test:.2f}")

# Output:
# Test Set Performance:
# MAE: 1164.47, MSE: 2119510.13, RMSE: 1455.85, R² (Test Set): %91.89

# ----------------------------------------------------------------------------------------------------------------------
# Single car prediction
# Manually input a single car's details
new_car = pd.DataFrame([[45000, 95000, 5, 1, 0, 'Gas']], columns=['Original Price', 'Mileage', 'Age', 'Owners', 'Accidents', 'Fuel_Type'])

# Perform One-Hot Encoding on 'Fuel_Type' for the new car
new_car_encoded = pd.get_dummies(new_car, columns=['Fuel_Type'], drop_first=True, dtype=int)

# Reindex the new_car_encoded DataFrame to match the training set's feature columns
# X.columns has the column names that the model expects (after one-hot encoding)
new_car_encoded = new_car_encoded.reindex(columns=X.columns, fill_value=0)

# Standardize using the previously fitted scaler
new_car_scaled = scaler_X.transform(new_car_encoded)

# Predict the price (in standardized form)
predicted_price_scaled = model.predict(new_car_scaled)

# Inverse transform to get the actual price
predicted_price = scaler_y.inverse_transform(predicted_price_scaled.reshape(-1, 1)).flatten()[0]

print(f"\nSingle Car Predicted Price - : ${predicted_price:.2f}")
# Output:
# Single Car Predicted Price - : $24397.14

# ----------------------------------------------------------------------------------------------------------------------
# creating a data set to use for prediction multiple car's prices
original_price_new = [50000, 45000, 42000, 35000, 31000, 33000]
mileage_new = [75000, 100000, 110000, 54000, 35000, 103000]
age_new = [8, 10, 12, 5, 3, 8]
owners_new = [1, 2, 2, 1, 1, 2]
accidents_new = [0, 1, 2, 1, 0, 0]
fuel_type_new = ['Gas', 'Diesel', 'Hybrid', 'Electric', 'Gas', 'Diesel']

df_new = pd.DataFrame({'Original Price': original_price_new, 'Mileage': mileage_new, 'Age': age_new,
                       'Owners': owners_new, 'Accidents': accidents_new , 'Fuel_Type': fuel_type_new})


# Perform One-Hot Encoding on 'Fuel_Type' for the new car data
df_new_encoded = pd.get_dummies(df_new, columns=['Fuel_Type'], drop_first=True, dtype=int)

# Reindex the new data to match the columns from the training data (in case some fuel types are missing in the new data)
df_new_encoded = df_new_encoded.reindex(columns=X.columns, fill_value=0)

# Standardize the new car data using the previously fitted scaler
df_new_scaled = scaler_X.transform(df_new_encoded)

# Predict the prices (in standardized form)
predicted_prices_scaled = model.predict(df_new_scaled)

# Inverse transform to get actual price values
predicted_prices = scaler_y.inverse_transform(predicted_prices_scaled.reshape(-1, 1)).flatten().round(2)

# Display the results
df_new['Predicted Price'] = predicted_prices

df_new['Depreciation (%)'] = ((df_new['Original Price'] - df_new['Predicted Price']) / df_new['Original Price']) * 100
df_new['Depreciation (%)'] = df_new['Depreciation (%)'].round(2)

print('\n', df_new)
# Output:
#     Original Price  Mileage  Age  Owners  Accidents Fuel_Type  Predicted Price  Depreciation (%)
# 0           50000    75000    8       1          0       Gas         28732.52             42.53
# 1           45000   100000   10       2          1    Diesel         19218.75             57.29
# 2           42000   110000   12       2          2    Hybrid         14168.74             66.26
# 3           35000    54000    5       1          1  Electric         17831.59             49.05
# 4           31000    35000    3       1          0       Gas         23015.39             25.76
# 5           33000   103000    8       2          0    Diesel         13733.78             58.38



