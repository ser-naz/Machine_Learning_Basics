import copy
import numpy as np
import pandas as pd

"""
Logistic Regression vs. Linear Regression

Linear regression and logistic regression are often grouped together because both start by computing a weighted sum of 
inputs, but they are fundamentally different in purpose and interpretation. Linear regression is designed to predict 
a continuous numeric value. It assumes that the relationship between the input features and the output is linear, so 
it fits the best straight line through the data. To measure how well that line fits, it uses Mean Squared Error (MSE), 
which penalizes predictions based on how far they are from the actual numeric target.

Logistic regression, in contrast, is built for classification problems, especially binary classification where the 
outcome is 0 or 1. Instead of trying to output a number directly like linear regression does, logistic regression 
outputs the probability that an observation belongs to class 1. It accomplishes this by taking the linear combination 
of inputs (just like linear regression) but then feeding that value through the sigmoid function, which squeezes it 
into the range 0 to 1. This makes the output naturally interpretable as a probability.

Because the prediction is a probability rather than a numeric value, squared error is no longer appropriate—it doesn’t 
reflect how uncertainty should be penalized. That’s why logistic regression uses log-loss (cross-entropy loss), which 
penalizes confident wrong predictions much more harshly than mildly incorrect ones. This aligns better with probability 
theory and produces stable gradients.

The final classification is made by applying a decision threshold—commonly 0.5. If the predicted probability is 0.5 or 
higher, the model outputs class 1; otherwise, class 0. This threshold can be changed depending on business needs 
(e.g., fraud detection or medical diagnosis may require lower thresholds to catch more positive cases).

Although the name includes the word “regression,” logistic regression is not a regression algorithm. It does not model 
a continuous output, and it does not try to minimize prediction distance. It is fundamentally a probabilistic 
classification model that uses a regression-like structure (a linear model) as a component inside a probability 
estimator. Its goal is to classify, not to predict continuous values.


Customer Churn Prediction
This project demonstrates a complete end-to-end implementation of logistic regression from scratch, without using 
machine-learning libraries. It serves both as a learning tool and a practical cheat sheet for understanding the 
fundamental mechanics behind logistic regression. The goal of the project is to predict customer churn—whether a 
customer will leave (1) or stay (0)—based on simple behavioral and billing features.

The dataset includes three input variables: 
Tenure Months: how long the customer has been with the company
Monthly Charges: the amount billed each month
Support Calls: the number of support calls made

The target variable, Churn, indicates whether the customer actually churned.

The project starts by performing feature scaling using standardization, ensuring that all features operate on comparable 
ranges and improving gradient descent stability. From there, the implementation manually defines the essential 
mathematical components of logistic regression:

the sigmoid function for probability generation
the logistic cost function (log-loss) with optional regularization
the gradient computation for both weights and bias
the gradient descent algorithm for iterative optimization
the prediction function that converts probabilities into class labels

All training logic is built from the ground up, including explicit loops for gradient accumulation to make the internal 
mechanics transparent. The training loop prints the cost function at regular intervals, showing how the model converges 
over time. After optimization finishes, the final learned parameters—weights and bias—are displayed, and the model is 
used to make a prediction on a test example.

This project highlights the complete workflow behind logistic regression without relying on scikit-learn. It reinforces 
how scaling, cost minimization, gradients, and probabilistic classification interact to form a fully functioning 
machine-learning algorithm. As a result, the project not only predicts churn but also provides a compact, reusable 
reference for understanding and explaining logistic regression during interviews or technical discussions.

After training, the final weights and bias are displayed, and the model makes a prediction for a test example, 
showing whether the customer is likely to churn (1) or stay (0).
"""

# Original data
data = {
    "Tenure Months": [3, 20, 59, 36, 19, 67, 19, 20, 71, 52,
                      12, 34, 45, 7, 28, 15, 39, 50, 22, 61,
                      18, 9, 25, 41, 13, 55, 30, 8, 66, 21,
                      17, 48, 37, 14, 44, 6, 51, 33, 29, 60,
                      24, 32, 11, 49, 16, 53, 38, 10, 47, 23,
                      35, 31, 27, 40, 26, 46, 5, 42, 2, 43,
                      36, 19, 9, 50, 21, 7, 39, 34, 12, 28,
                      22, 56, 14, 33, 48, 11, 61, 6, 45, 37,
                      8, 54, 13, 62, 18, 35, 29, 49, 16, 27,
                      4, 52, 23, 41, 20, 5, 46, 30, 7, 36],
    "Monthly Charges": [113.00, 27.04, 40.89, 87.11, 55.86, 45.42, 49.53, 52.26, 104.87, 33.66,
                        60.50, 77.25, 88.90, 39.75, 99.00, 41.25, 72.00, 63.50, 50.00, 108.00,
                        53.50, 29.75, 85.50, 47.25, 69.00, 94.50, 37.00, 82.00, 97.25, 31.50,
                        74.75, 66.50, 58.00, 46.25, 80.00, 36.50, 68.00, 73.25, 54.50, 100.00,
                        62.75, 48.50, 55.25, 83.00, 44.00, 75.50, 61.25, 38.00, 71.00, 56.75,
                        65.00, 52.25, 59.50, 81.00, 57.75, 79.50, 33.25, 77.75, 26.50, 76.00,
                        60.25, 43.00, 35.50, 87.50, 50.25, 32.75, 70.00, 62.50, 45.00, 55.50,
                        51.25, 95.00, 39.50, 67.25, 84.50, 36.25, 102.00, 34.50, 88.75, 72.50,
                        40.00, 98.50, 41.75, 105.25, 47.50, 78.00, 53.25, 90.00, 42.50, 49.75,
                        29.00, 101.50, 54.25, 86.75, 57.00, 38.50, 93.00, 61.75, 43.25, 82.50],
    "Support Calls": [4, 1, 1, 0, 2, 2, 0, 2, 1, 0,
                      3, 0, 1, 4, 2, 1, 3, 0, 2, 4,
                      1, 3, 0, 2, 4, 0, 3, 1, 2, 4,
                      0, 2, 3, 1, 0, 4, 2, 1, 3, 0,
                      2, 4, 1, 3, 0, 2, 4, 1, 3, 0,
                      2, 4, 1, 3, 0, 2, 4, 1, 3, 0,
                      2, 4, 1, 3, 0, 2, 4, 1, 3, 0,
                      2, 4, 1, 3, 0, 2, 4, 1, 3, 0,
                      2, 4, 1, 3, 0, 2, 4, 1, 3, 0,
                      2, 4, 1, 3, 0, 2, 4, 1, 3, 0],
    "Churn": [0, 0, 0, 0, 1, 0, 0, 1, 1, 0,
              0, 0, 1, 1, 0, 0, 1, 0, 1, 1,
              0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
              0, 0, 1, 0, 1, 0, 1, 0, 1, 0,
              1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
              1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
              1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
              1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
              1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
              1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
}

# Crate data frame
df = pd.DataFrame(data)

# Define Features and Target
X_features = df.drop("Churn", axis=1).to_numpy()
y_target = df["Churn"].to_numpy()

# ----------------------------------------------------------------------------------------------------------------------
# Feature scaling
# Standardizes input features so they all have mean = 0 and standard deviation = 1.
# Standardization improves gradient descent convergence and ensures that features with large numeric ranges don’t
# dominate the optimization.
# num: a NumPy array of shape (m, n), where m is the number of samples and n is the number of features.

def feature_scaling(num):
    """Applies Mean Normalization to features or target variable."""
    # Compute the mean and standard deviation of the data
    mu = np.mean(num, axis=0)
    sigma = np.std(num, axis=0)
    # Return the normalized data, along with the mean and standard deviation for later use
    return (num - mu) / sigma, mu, sigma

# X_features contains raw feature values: tenure, monthly charges, support calls.
# feature_scaling transforms each feature to a standardized scale.
# X_scaled is now ready for gradient descent—each feature roughly ranges between -2 and +2.
# X_mu and X_sigma are saved to scale future test examples consistently.
X_scaled, X_mu, X_sigma = feature_scaling(X_features)

# ----------------------------------------------------------------------------------------------------------------------
# Logistic Regression functions

# the sigmoid function - Converts any real-valued number (z) into a probability between 0 and 1.
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# ----------------------------------------------------------------------------------------------------------------------
# Computes the logistic regression cost (log-loss or cross-entropy loss) for the current model parameters w and b.
# cost: scalar value representing how well the model fits the data. Lower is better.
def compute_cost(X, y, w, b, lambda_=0):
    m = X.shape[0]
    cost = 0
    for i in range(m):
        f_wb = sigmoid(np.dot(X[i], w) + b)
        # Avoid log(0) errors
        f_wb = min(max(f_wb, 1e-10), 1 - 1e-10)
        cost += -y[i] * np.log(f_wb) - (1 - y[i]) * np.log(1 - f_wb)
    cost /= m
    # Regularization
    cost += (lambda_ / (2 * m)) * np.sum(w ** 2)
    return cost

# ----------------------------------------------------------------------------------------------------------------------
# compute_gradient calculates how much each weight and bias should be adjusted to reduce the logistic regression cost.
# It does this by measuring the difference between predicted probabilities (sigmoid outputs) and actual labels, averaged
# over all samples. Unlike linear regression, where gradients are based on numeric errors and the cost uses Mean Squared
# Error (MSE), logistic regression accounts for the probabilistic nature of predictions using log-loss. The function also
# optionally includes regularization to prevent overfitting.
def compute_gradient(X, y, w, b, lambda_=0):
    m, n = X.shape
    dj_dw = np.zeros(n)
    dj_db = 0.0
    for i in range(m):
        f_wb = sigmoid(np.dot(X[i], w) + b)
        err = f_wb - y[i]
        dj_db += err
        for j in range(n):
            dj_dw[j] += err * X[i, j]
    dj_db /= m
    dj_dw = dj_dw / m + (lambda_ / m) * w
    return dj_dw, dj_db

# ----------------------------------------------------------------------------------------------------------------------
# gradient_descent iteratively updates the weights and bias to minimize the logistic regression cost. At each step,
# it calculates the gradients using compute_gradient, adjusts the parameters by a fraction of the gradient (alpha), and
# records the cost to track progress. Unlike linear regression, the updates are based on probabilistic errors from
# sigmoid outputs rather than numeric errors, reflecting the probabilistic nature of logistic regression. Printing the
# cost periodically helps monitor convergence, and the function returns the final optimized parameters along with the
# cost history.
# Convergence refers to the point during training when the cost function stops decreasing significantly with further
# iterations. In other words, the model’s parameters (weights and bias) have reached values that minimize the cost as
# much as possible given the data and learning rate.
def gradient_descent(X, y, w_in, b_in, alpha, num_iters):
    w = copy.deepcopy(w_in)
    b = b_in
    J_history = []
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(X, y, w, b)
        w -= alpha * dj_dw
        b -= alpha * dj_db
        J_history.append(compute_cost(X, y, w, b))
        if i % max(1, num_iters // 10) == 0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]:.4f}")
    return w, b, J_history

# ----------------------------------------------------------------------------------------------------------------------
# Predict uses the trained weights and bias to classify new samples. For each input, it computes the linear combination
# of features, applies the sigmoid to get a probability, and then assigns a class label: 1 if the probability ≥ 0.5,
# otherwise 0. This threshold converts probabilistic outputs into discrete predictions. Unlike linear regression, which
# outputs continuous numeric values, logistic regression predictions reflect class membership probabilities and are used
# for classification.
# m = 100 → the number of training examples.
# n = X.shape[1] → the number of features (tenure, monthly charges, support calls).
def predict(X, w, b):
    m = X.shape[0]
    preds = np.zeros(m)
    for i in range(m):
        preds[i] = 1 if sigmoid(np.dot(X[i], w) + b) >= 0.5 else 0
    return preds

# ----------------------------------------------------------------------------------------------------------------------
# Initializing parameters—weights to zeros, bias to zero, and setting the learning rate (alpha) and number of
# iterations—is the same in both linear and logistic regression.
initial_w = np.zeros(X_scaled.shape[1])
initial_b = 0
alpha = 0.1
num_iters = 500

# ----------------------------------------------------------------------------------------------------------------------
# Train logistic regression
w_final, b_final, J_history = gradient_descent(X_scaled, y_target, initial_w, initial_b, alpha, num_iters)
print("\nFinal parameters:")
print("w:", w_final)
print("b:", b_final)

# ----------------------------------------------------------------------------------------------------------------------
# Make prediction for a single customer
# Test example with specific feature values: tenure, monthly charges, support calls
X_test = np.array([[20, 70, 2]])

# Scale test using training mean and std. # X_mu and X_sigma were saved to scale test examples consistently.
X_test_scaled = (X_test - X_mu) / X_sigma

# Predict function uses the trained weights (w_final) and bias (b_final) to classify the scaled test example.
prediction = predict(X_test_scaled, w_final, b_final)
print("Prediction for test example:", prediction)

# Output:
# Iteration    0: Cost 0.6914
# Iteration   50: Cost 0.6687
# Iteration  100: Cost 0.6675
# Iteration  150: Cost 0.6674
# Iteration  200: Cost 0.6674
# Iteration  250: Cost 0.6674
# Iteration  300: Cost 0.6674
# Iteration  350: Cost 0.6674
# Iteration  400: Cost 0.6674
# Iteration  450: Cost 0.6674
#
# Final parameters:
# w: [-0.17644119 -0.2392291   0.25741415]
# b: -0.12559317690637212
# Prediction for test example: [0.]
#
# [0.] -- meaning the customer is likely to stay
# Iteration cost values: Show how the cost decreased over training and eventually converged around 0.6674, indicating
# the model reached stable parameters. After 150 iterations, there was no significant change.

# ----------------------------------------------------------------------------------------------------------------------
# Make prediction for multiple customer
X_test_multi = np.array([
    [20, 70, 2],  # Customer 1
    [10, 50, 3],  # Customer 2
    [60, 90, 1]   # Customer 3
])

# Scale test using training mean and std. # X_mu and X_sigma were saved to scale test examples consistently.
X_test_multi_scaled = (X_test_multi - X_mu) / X_sigma

# Predict function uses the trained weights (w_final) and bias (b_final) to classify the scaled test example.
predictions = predict(X_test_multi_scaled, w_final, b_final)
print("\nPredictions for multiple customers:", predictions)

# Output:
# Predictions for multiple customers: [0. 1. 0.]
# churn (1) means the model predicts Customer 2 is likely to leave. Customer 1 and 3 are likely to stay

# ----------------------------------------------------------------------------------------------------------------------
# Compute the predicted probabilities for multiple customers before applying the 0.5 threshold.
# This gives you a sense of how confident the model is for each prediction.
# Probabilities give more nuanced insight than just 0/1
def predict_proba(X, w, b):
    """
    Returns predicted probabilities for each sample.
    """
    m = X.shape[0]
    probs = np.zeros(m)
    for i in range(m):
        probs[i] = sigmoid(np.dot(X[i], w) + b)
    return probs

# Get probabilities
probs = predict_proba(X_test_multi_scaled, w_final, b_final)
print("\nPredicted probabilities:", probs)

# Output:
# Predicted probabilities: [0.48173909 0.60518174 0.2941717 ]

# Customer 3 → predicted probability 0.29
# This is the lowest among the three customers, meaning the model thinks they are least likely to churn.
# Essentially, the lower the probability, the more confident the model is that the customer will stay.