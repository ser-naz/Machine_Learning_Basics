import numpy as np
import matplotlib.pyplot as plt

"""
Linear Regression

This module demonstrates the application of supervised learning using linear regression to predict continuous outcomes. 
By utilizing historical data, the model learns to identify the relationship between input features 
(such as house size, number of bedrooms, floors, and age) and a TARGET variable (house price).

Features (X_train): The features represent the independent variables 
(like size, number of bedrooms, number of floors, and age of the house) that will be used to predict the target (price).
Target (y_train): The target variable represents the dependent variable, which is the price of the house in this case.

Feature Scaling: 
Normalization of features and target variable to ensure consistent data processing and improve model performance.

Model Setup:
You initialize the weights (w) and bias (b), which will be optimized during training. 
These weights represent how much each feature (input variable) influences the predicted price.
The model predicts the price by multiplying each feature by its corresponding weight and adding the bias.

Cost Function:
The cost function computes how well the model's predictions match the actual target values. 
In the code, Mean Squared Error (MSE) is used as the cost function.
The goal during training is to minimize this cost function by adjusting the weights and bias.

Gradient Descent:
Gradient descent optimizes the weights (w) and bias (b). 
Gradient descent iteratively adjusts the parameters to reduce the error between predicted and actual prices.

Prediction:
After training, the optimized weights and bias are used to make predictions for new data points [2000, 4, 1, 30].
"""

def feature_scaling(num):
    """Applies Mean Normalization to features or target variable."""
    # Compute the mean and standard deviation of the data
    mu = np.mean(num, axis=0)
    sigma = np.std(num, axis=0)
    # Return the normalized data, along with the mean and standard deviation for later use
    return (num - mu) / sigma, mu, sigma
# ----------------------------------------------------------------------------------------------------------------------

# Dataset: multiple features (size, bedrooms, floors, age) and target (price in $1000s)
X = np.array([[2104, 5, 1, 45],
              [1416, 3, 2, 40],
              [852, 2, 1, 35]])


# Example with only one feature - the size of the house
# X = np.array([[2104],
#                     [1416],
#                     [852]])


y = np.array([460, 232, 178])  # Target: Price of houses (in $1000s)

# Input Features: [2104, 5, 1, 45]  (size, bedrooms, floors, age)
# Target (Price): 460
# ----------------------------------------------------------------------------------------------------------------------

# plot a figure with 4 side-by-side scatter plots, where:
# Each plot corresponds to a different feature from X
# The x-axis of each plot represents a feature, and the y-axis represents the target values (y)
# A shared y-axis and labeled axes make the plots easier to compare
# fig - figure object is the overall container for the entire visualization. It holds everything, including subplots, axes, labels, legends, and titles
# ax - axes object represents a single plot within the figure. It contains the actual data visualization, such as scatter plots, line plots, etc
# ax defines the coordinate system (x-axis and y-axis) and provides the methods to plot data, set axis labels, titles, and customize appearance
#  ax uses ax.plot(), ax.scatter(), ax.set_xlabel(), ax.set_ylabel(), and similar methods to control what gets plotted and how
#  plt.subplot() takes three arguments, which define the layout and position of a subplot within a figure: plt.subplot(nrows, ncols, index)
X_features = ['size(sqft)', 'bedrooms', 'floors', 'age']
fig, ax = plt.subplots(1, len(X[0]), figsize=(12, 3), sharey=True)
for i in range(len(ax)):
    ax[i].scatter(X[:, i], y)
    ax[i].set_xlabel(X_features[i])
ax[0].set_ylabel("Price (1000's)")
plt.show()
# ----------------------------------------------------------------------------------------------------------------------

# Apply feature scaling to normalize the features and the target variable
# Feature scaling helps improve the performance of gradient descent
X, mu_X, sigma_X = feature_scaling(X)  # Normalizing the features
y, mu_y, sigma_y = feature_scaling(y)  # Normalizing the target
# ----------------------------------------------------------------------------------------------------------------------

# Initialize model parameters (weights and bias)
# We start with zero weights and bias to begin the gradient descent optimization
initial_w = np.zeros(X.shape[1])  # Initialize weights to zero for all features
initial_b = 0  # Initialize bias to zero
# ----------------------------------------------------------------------------------------------------------------------
def compute_cost(X, y, w, b):
    """Compute the cost function using Mean Squared Error."""
    m = X.shape[0]  # Number of training examples
    # Compute the cost function: this gives us a measure of the model's error
    cost = np.sum((np.dot(X, w) + b - y) ** 2) / (2 * m)
    return cost

def compute_gradient(X, y, w, b):
    """Compute gradients for weight and bias."""
    m = X.shape[0]  # Number of training examples
    # Compute the difference between predicted and actual values (errors)
    error = np.dot(X, w) + b - y
    # Compute gradients for each weight and bias (how much they need to be adjusted)
    dj_dw = np.dot(X.T, error) / m  # Gradient for weights
    dj_db = np.sum(error) / m  # Gradient for bias
    return dj_dw, dj_db

def gradient_descent(X, y, w, b, alpha, num_iters):
    """Perform gradient descent to optimize weights and bias."""
    J_history = []  # List to store the cost at each iteration for plotting
    for i in range(num_iters):
        # Calculate gradients (how much to change the parameters)
        dj_dw, dj_db = compute_gradient(X, y, w, b)
        # Update the weights and bias using the learning rate (alpha)
        w -= alpha * dj_dw  # Update the weights
        b -= alpha * dj_db  # Update the bias
        # Calculate the cost after the update and store it for plotting
        J_history.append(compute_cost(X, y, w, b))
    return w, b, J_history

# Hyper-parameters for gradient descent
# The normal range for the learning rate (α) typically falls between 0.0001 and 1.0
alpha = 0.01  # 0.01 is often a reasonable starting point
# The learning rate controls how large each step is when the model updates the weights and bias.
# Essentially, it controls how quickly or slowly the model moves towards minimizing the cost function.
# A larger learning rate means the model will take larger steps in adjusting the weights,
# which can lead to faster learning but also risks overshooting the optimal solution.
# A smaller learning rate means the model will take smaller, more cautious steps,
# which can result in more precise convergence but might take longer to reach the optimal solution.


# Iterations: Each iteration of gradient descent means one update of the weights and bias.
# The model evaluates the current weights, calculates the gradient,
# and updates the weights accordingly. This process is repeated for the number of iterations specified.
num_iters = 500  # Number of iterations (steps) to run gradient descent
# ----------------------------------------------------------------------------------------------------------------------

# Train the model using gradient descent
# This will optimize the weights and bias based on the training data
w_final, b_final, J_history = gradient_descent(X, y, initial_w, initial_b, alpha, num_iters)

# ----------------------------------------------------------------------------------------------------------------------
# Predict price for a new house (after scaling)
new_house_features = np.array([2000, 4, 1, 30])  # Features for the new house (size, bedrooms, etc.)

# Example with only one feature - the size of the house
# new_house_features = np.array([[2000]])  - Keeping it 2D

# Apply the same scaling as the training data to ensure consistency
new_house_features = (new_house_features - mu_X) / sigma_X
# ----------------------------------------------------------------------------------------------------------------------
# Use the trained model to predict the price of the new house
predicted_price = np.dot(new_house_features, w_final) + b_final

# Denormalize the predicted price to bring it back to the original scale
# This reverses the feature scaling transformation we applied earlier
predicted_price = predicted_price * sigma_y + mu_y
# Output the predicted price (in $1000s)
print(f"Predicted price: {predicted_price:.2f} ($1000s)")

# Output: Predicted price: 285.27 ($1000s)


# Plot the cost function reduction over iterations to visualize the training process
plt.plot(J_history)
plt.xlabel('Iterations')  # X-axis: Number of iterations
plt.ylabel('Cost')  # Y-axis: Cost (error) value
plt.title('Cost Function Reduction Over Time')  # Title of the plot
plt.show()


"""
The plot shows how the cost function (or error) changes as the model trains over multiple iterations. 
It's a visualization of the model's learning process and how it improves its predictions over time.

The Cost Function

In linear regression, cost function is used to measure how well the model is performing. 
The most common cost function for linear regression is Mean Squared Error (MSE), 
which calculates the average squared difference between the predicted and actual target values (this case, house prices).
The lower the cost, the better the model's predictions are.

The Role of Gradient Descent

Gradient descent is the optimization algorithm used to minimize the cost function. 
The idea is to adjust the weights and bias step by step in the direction that reduces the cost function. 
Gradient descent aims to find the set of parameters (weights and bias) that result in the lowest possible cost function.

At each iteration of gradient descent, the algorithm:
Calculates the gradient (partial derivatives) of the cost function with respect to the weights and bias.
Adjusts the weights and bias to move in the direction that reduces the cost (i.e., the gradients are subtracted from the current weights).

Plot Shows
The J_history list stores the cost function value at each iteration of gradient descent. 
showing how the cost function value changes as the model learns.

X-axis (Iterations): Represents the number of times the model has gone through training data and updated its weights.
Y-axis (Cost): Represents the value of the cost function after each iteration. 
A lower value indicates better performance (i.e., the model's predictions are closer to the actual values).

The Logic Behind the Plot
Initial iterations: At the start, the model's weights are set to zero or random values, 
so the predictions are likely far from the actual target values, resulting in a high cost.
Training process: As gradient descent iterates, the weights and bias are updated to improve the model's predictions. 
Therefore, the cost function decreases over time.
Convergence: Ideally, the cost function should eventually level off as the model converges to the optimal weights. 
This means further iterations won't significantly improve the model, and the training process is complete.

This plot helps you visualize whether the model is learning effectively:
If the cost is decreasing steadily, it means that gradient descent is working and the model is improving.
If the cost does not decrease (or increases), 
it could indicate problems with the learning rate, the data, or the model's ability to fit the data.
"""