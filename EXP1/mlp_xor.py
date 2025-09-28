import numpy as np

# Activation function (sigmoid)
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Derivative of the activation function
def sigmoid_derivative(x):
    return x * (1 - x)

# Multilayer Perceptron class
class MLP:
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Initialize weights and biases for the hidden and output layers
        self.weights_hidden = np.random.uniform(size=(self.input_dim, self.hidden_dim))
        self.bias_hidden = np.random.uniform(size=(1, self.hidden_dim))
        self.weights_output = np.random.uniform(size=(self.hidden_dim, self.output_dim))
        self.bias_output = np.random.uniform(size=(1, self.output_dim))
    
    def train(self, X, y, epochs=1000, learning_rate=0.1):
        for epoch in range(epochs):
            # --- Forward Propagation ---
            hidden_layer_input = np.dot(X, self.weights_hidden) + self.bias_hidden
            hidden_layer_output = sigmoid(hidden_layer_input)
            
            output_layer_input = np.dot(hidden_layer_output, self.weights_output) + self.bias_output
            predicted_output = sigmoid(output_layer_input)
            
            # --- Backpropagation ---
            error = y - predicted_output
            output_gradient = sigmoid_derivative(predicted_output) * error
            
            hidden_error = output_gradient.dot(self.weights_output.T)
            hidden_gradient = sigmoid_derivative(hidden_layer_output) * hidden_error
            
            # --- Update Weights and Biases ---
            self.weights_output += learning_rate * hidden_layer_output.T.dot(output_gradient)
            self.bias_output += learning_rate * np.sum(output_gradient, axis=0, keepdims=True)
            
            self.weights_hidden += learning_rate * X.T.dot(hidden_gradient)
            self.bias_hidden += learning_rate * np.sum(hidden_gradient, axis=0, keepdims=True)
    
    def predict(self, X):
        hidden_layer_input = np.dot(X, self.weights_hidden) + self.bias_hidden
        hidden_layer_output = sigmoid(hidden_layer_input)
        
        output_layer_input = np.dot(hidden_layer_output, self.weights_output) + self.bias_output
        predicted_output = sigmoid(output_layer_input)
        
        return np.round(predicted_output)

# XOR Gate Input and Output
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

# Create and train the MLP for XOR Gate
mlp = MLP(input_dim=2, hidden_dim=2, output_dim=1)
mlp.train(X, y, epochs=10000, learning_rate=0.1)

# Test the XOR Gate
predictions = mlp.predict(X)
print("Predictions:")
print(predictions)

# Additional analysis
print("\nActual vs Predicted:")
for i in range(len(X)):
    print(f"Input: {X[i]}, Expected: {y[i][0]}, Predicted: {predictions[i][0]}")