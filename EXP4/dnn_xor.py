import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Sample input data and corresponding labels
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

# Initialize random weights and biases for hidden layers
np.random.seed(42)
input_dim = X.shape[1]
output_dim = y.shape[1]
hidden_dim1 = 4
hidden_dim2 = 3

W1 = np.random.randn(input_dim, hidden_dim1)
b1 = np.zeros((1, hidden_dim1))
W2 = np.random.randn(hidden_dim1, hidden_dim2)
b2 = np.zeros((1, hidden_dim2))
W3 = np.random.randn(hidden_dim2, output_dim)
b3 = np.zeros((1, output_dim))

# Hyperparameters
learning_rate = 0.1
epochs = 10000

# Training the DNN with backpropagation
for epoch in range(epochs):
    # Forward pass
    hidden_layer1_output = sigmoid(np.dot(X, W1) + b1)
    hidden_layer2_output = sigmoid(np.dot(hidden_layer1_output, W2) + b2)
    output_layer_output = sigmoid(np.dot(hidden_layer2_output, W3) + b3)
    
    # Backward pass
    output_error = y - output_layer_output
    output_delta = output_error * sigmoid_derivative(output_layer_output)
    
    hidden_error2 = np.dot(output_delta, W3.T)
    hidden_delta2 = hidden_error2 * sigmoid_derivative(hidden_layer2_output)
    
    hidden_error1 = np.dot(hidden_delta2, W2.T)
    hidden_delta1 = hidden_error1 * sigmoid_derivative(hidden_layer1_output)
    
    # Update weights and biases
    W3 += learning_rate * np.dot(hidden_layer2_output.T, output_delta)
    b3 += learning_rate * np.sum(output_delta, axis=0, keepdims=True)
    
    W2 += learning_rate * np.dot(hidden_layer1_output.T, hidden_delta2)
    b2 += learning_rate * np.sum(hidden_delta2, axis=0, keepdims=True)
    
    W1 += learning_rate * np.dot(X.T, hidden_delta1)
    b1 += learning_rate * np.sum(hidden_delta1, axis=0, keepdims=True)

# Prediction after training
predicted_output = sigmoid(np.dot(sigmoid(np.dot(sigmoid(np.dot(X, W1) + b1), W2) + b2), W3) + b3)

print("Predicted Output:")
print(predicted_output)