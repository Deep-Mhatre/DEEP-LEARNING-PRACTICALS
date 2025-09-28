import numpy as np

# Sample input data and corresponding labels
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])  # Input features
y = np.array([[0], [1], [1], [0]])

# Initialize random weights and bias
np.random.seed(42)
input_dim = X.shape[1]
output_dim = y.shape[1]
hidden_dim = 4  # ISSUE 1: Increased from 2 to 4 for better capacity

# ISSUE 2: Better weight initialization (Xavier initialization)
W1 = np.random.randn(input_dim, hidden_dim) * 0.5  # Scaled down initial weights
W2 = np.random.randn(hidden_dim, output_dim) * 0.5  # Scaled down initial weights
b1 = np.zeros((1, hidden_dim))  # Bias for hidden layer
b2 = np.zeros((1, output_dim))  # Bias for output layer

# Hyperparameters
learning_rate = 1.0  # ISSUE 3: Increased from 0.01 to 1.0 for faster convergence
epochs = 10000  # ISSUE 4: Increased from 1000 to 10000 for more training
batch_size = 1

# Stochastic Gradient Descent
for epoch in range(epochs):
    # Shuffle the data
    indices = np.random.permutation(X.shape[0])
    X_shuffled = X[indices]
    y_shuffled = y[indices]
    
    for i in range(0, X.shape[0], batch_size):
        # Mini-batch training data
        X_batch = X_shuffled[i:i + batch_size]
        y_batch = y_shuffled[i:i + batch_size]
        
        # Forward pass
        hidden_layer_output = np.dot(X_batch, W1) + b1
        hidden_layer_activation = 1 / (1 + np.exp(-hidden_layer_output))
        output_layer_output = np.dot(hidden_layer_activation, W2) + b2
        predicted_output = 1 / (1 + np.exp(-output_layer_output))
        
        # Backward pass
        output_error = y_batch - predicted_output
        output_delta = output_error * (predicted_output * (1 - predicted_output))
        hidden_error = np.dot(output_delta, W2.T)
        hidden_delta = hidden_error * (hidden_layer_activation * (1 - hidden_layer_activation))
        
        # Update weights and biases
        W2 += learning_rate * np.dot(hidden_layer_activation.T, output_delta)
        b2 += learning_rate * np.sum(output_delta, axis=0, keepdims=True)
        W1 += learning_rate * np.dot(X_batch.T, hidden_delta)
        b1 += learning_rate * np.sum(hidden_delta, axis=0, keepdims=True)
    
    # ISSUE 5: Added progress monitoring
    if (epoch + 1) % 2000 == 0:
        # Check current performance
        h_out = np.dot(X, W1) + b1
        h_act = 1 / (1 + np.exp(-h_out))
        o_out = np.dot(h_act, W2) + b2
        pred = 1 / (1 + np.exp(-o_out))
        loss = np.mean((y - pred) ** 2)
        print(f"Epoch {epoch + 1}, Loss: {loss:.6f}")

# Prediction after training
hidden_layer_output = np.dot(X, W1) + b1
hidden_layer_activation = 1 / (1 + np.exp(-hidden_layer_output))
output_layer_output = np.dot(hidden_layer_activation, W2) + b2
predicted_output = 1 / (1 + np.exp(-output_layer_output))

print("\n" + "="*50)
print("FINAL RESULTS")
print("="*50)
print("Input -> Expected -> Predicted -> Rounded")
for i in range(len(X)):
    print(f"{X[i]} -> {y[i][0]} -> {predicted_output[i][0]:.6f} -> {np.round(predicted_output[i][0])}")

print(f"\nAccuracy: {np.mean(np.round(predicted_output).flatten() == y.flatten()) * 100:.1f}%")

"""
ISSUES IN THE ORIGINAL CODE:

1. INSUFFICIENT HIDDEN LAYER CAPACITY:
   - Original: hidden_dim = 2
   - Fixed: hidden_dim = 4
   - Problem: With only 2 hidden neurons, the network had limited capacity to learn the XOR function

2. POOR WEIGHT INITIALIZATION:
   - Original: W1 = np.random.randn(input_dim, hidden_dim) (values too large)
   - Fixed: W1 = np.random.randn(input_dim, hidden_dim) * 0.5 (scaled down)
   - Problem: Large initial weights can cause saturation in sigmoid function

3. LEARNING RATE TOO LOW:
   - Original: learning_rate = 0.01
   - Fixed: learning_rate = 1.0
   - Problem: Very slow convergence with small learning rate for this simple problem

4. INSUFFICIENT TRAINING EPOCHS:
   - Original: epochs = 1000
   - Fixed: epochs = 10000
   - Problem: Not enough iterations for SGD to converge properly

5. NO TRAINING MONITORING:
   - Original: No progress tracking
   - Fixed: Added loss monitoring every 2000 epochs
   - Problem: Couldn't see if training was progressing or stuck

6. ALGORITHM CHOICE:
   - SGD with batch_size=1 is more noisy than batch gradient descent
   - For small datasets like XOR (4 samples), batch GD often works better
   - SGD is beneficial for larger datasets where batch GD is computationally expensive

The main issue was that the combination of small network capacity, poor initialization, 
low learning rate, and insufficient training time prevented the network from learning 
the XOR function effectively.
"""