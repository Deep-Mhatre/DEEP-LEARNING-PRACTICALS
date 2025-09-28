import numpy as np
import time

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# XOR Dataset
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

print("="*80)
print("COMPARISON OF DIFFERENT NEURAL NETWORK APPROACHES FOR XOR PROBLEM")
print("="*80)

# 1. Simple MLP (2-layer: Input -> Hidden -> Output)
print("\n1. SIMPLE MLP (2-LAYER)")
print("-" * 40)

np.random.seed(42)
W1_simple = np.random.uniform(size=(2, 4))
b1_simple = np.random.uniform(size=(1, 4))
W2_simple = np.random.uniform(size=(4, 1))
b2_simple = np.random.uniform(size=(1, 1))

start_time = time.time()
for epoch in range(5000):
    # Forward pass
    hidden = sigmoid(np.dot(X, W1_simple) + b1_simple)
    output = sigmoid(np.dot(hidden, W2_simple) + b2_simple)
    
    # Backward pass
    error = y - output
    output_delta = sigmoid_derivative(output) * error
    hidden_error = output_delta.dot(W2_simple.T)
    hidden_delta = sigmoid_derivative(hidden) * hidden_error
    
    # Update weights
    W2_simple += 0.1 * hidden.T.dot(output_delta)
    b2_simple += 0.1 * np.sum(output_delta, axis=0, keepdims=True)
    W1_simple += 0.1 * X.T.dot(hidden_delta)
    b1_simple += 0.1 * np.sum(hidden_delta, axis=0, keepdims=True)

simple_time = time.time() - start_time
simple_pred = sigmoid(np.dot(sigmoid(np.dot(X, W1_simple) + b1_simple), W2_simple) + b2_simple)
simple_acc = np.mean(np.round(simple_pred).flatten() == y.flatten()) * 100

print(f"Architecture: Input(2) -> Hidden(4) -> Output(1)")
print(f"Parameters: {W1_simple.size + b1_simple.size + W2_simple.size + b2_simple.size}")
print(f"Training Time: {simple_time:.4f}s")
print(f"Accuracy: {simple_acc:.1f}%")

# 2. SGD MLP
print("\n2. SGD MLP (2-LAYER)")
print("-" * 40)

np.random.seed(42)
W1_sgd = np.random.randn(2, 4) * 0.5
b1_sgd = np.zeros((1, 4))
W2_sgd = np.random.randn(4, 1) * 0.5
b2_sgd = np.zeros((1, 1))

start_time = time.time()
for epoch in range(5000):
    indices = np.random.permutation(X.shape[0])
    X_shuffled = X[indices]
    y_shuffled = y[indices]
    
    for i in range(X.shape[0]):
        X_batch = X_shuffled[i:i+1]
        y_batch = y_shuffled[i:i+1]
        
        # Forward pass
        hidden = sigmoid(np.dot(X_batch, W1_sgd) + b1_sgd)
        output = sigmoid(np.dot(hidden, W2_sgd) + b2_sgd)
        
        # Backward pass
        output_error = y_batch - output
        output_delta = output_error * (output * (1 - output))
        hidden_error = np.dot(output_delta, W2_sgd.T)
        hidden_delta = hidden_error * (hidden * (1 - hidden))
        
        # Update weights
        W2_sgd += 1.0 * np.dot(hidden.T, output_delta)
        b2_sgd += 1.0 * np.sum(output_delta, axis=0, keepdims=True)
        W1_sgd += 1.0 * np.dot(X_batch.T, hidden_delta)
        b1_sgd += 1.0 * np.sum(hidden_delta, axis=0, keepdims=True)

sgd_time = time.time() - start_time
sgd_pred = sigmoid(np.dot(sigmoid(np.dot(X, W1_sgd) + b1_sgd), W2_sgd) + b2_sgd)
sgd_acc = np.mean(np.round(sgd_pred).flatten() == y.flatten()) * 100

print(f"Architecture: Input(2) -> Hidden(4) -> Output(1)")
print(f"Parameters: {W1_sgd.size + b1_sgd.size + W2_sgd.size + b2_sgd.size}")
print(f"Training Time: {sgd_time:.4f}s")
print(f"Accuracy: {sgd_acc:.1f}%")

# 3. Deep Neural Network (3-layer: Input -> Hidden1 -> Hidden2 -> Output)
print("\n3. DEEP NEURAL NETWORK (3-LAYER)")
print("-" * 40)

np.random.seed(42)
W1_deep = np.random.randn(2, 4)
b1_deep = np.zeros((1, 4))
W2_deep = np.random.randn(4, 3)
b2_deep = np.zeros((1, 3))
W3_deep = np.random.randn(3, 1)
b3_deep = np.zeros((1, 1))

start_time = time.time()
for epoch in range(5000):
    # Forward pass
    hidden1 = sigmoid(np.dot(X, W1_deep) + b1_deep)
    hidden2 = sigmoid(np.dot(hidden1, W2_deep) + b2_deep)
    output = sigmoid(np.dot(hidden2, W3_deep) + b3_deep)
    
    # Backward pass
    output_error = y - output
    output_delta = output_error * sigmoid_derivative(output)
    
    hidden_error2 = np.dot(output_delta, W3_deep.T)
    hidden_delta2 = hidden_error2 * sigmoid_derivative(hidden2)
    
    hidden_error1 = np.dot(hidden_delta2, W2_deep.T)
    hidden_delta1 = hidden_error1 * sigmoid_derivative(hidden1)
    
    # Update weights
    W3_deep += 0.1 * np.dot(hidden2.T, output_delta)
    b3_deep += 0.1 * np.sum(output_delta, axis=0, keepdims=True)
    W2_deep += 0.1 * np.dot(hidden1.T, hidden_delta2)
    b2_deep += 0.1 * np.sum(hidden_delta2, axis=0, keepdims=True)
    W1_deep += 0.1 * np.dot(X.T, hidden_delta1)
    b1_deep += 0.1 * np.sum(hidden_delta1, axis=0, keepdims=True)

deep_time = time.time() - start_time
deep_pred = sigmoid(np.dot(sigmoid(np.dot(sigmoid(np.dot(X, W1_deep) + b1_deep), W2_deep) + b2_deep), W3_deep) + b3_deep)
deep_acc = np.mean(np.round(deep_pred).flatten() == y.flatten()) * 100
deep_params = W1_deep.size + b1_deep.size + W2_deep.size + b2_deep.size + W3_deep.size + b3_deep.size

print(f"Architecture: Input(2) -> Hidden1(4) -> Hidden2(3) -> Output(1)")
print(f"Parameters: {deep_params}")
print(f"Training Time: {deep_time:.4f}s")
print(f"Accuracy: {deep_acc:.1f}%")

# Summary comparison
print("\n" + "="*80)
print("SUMMARY COMPARISON")
print("="*80)
print(f"{'Method':<20} {'Parameters':<12} {'Time (s)':<10} {'Accuracy':<10}")
print("-" * 60)
print(f"{'Simple MLP':<20} {W1_simple.size + b1_simple.size + W2_simple.size + b2_simple.size:<12} {simple_time:<10.4f} {simple_acc:<10.1f}%")
print(f"{'SGD MLP':<20} {W1_sgd.size + b1_sgd.size + W2_sgd.size + b2_sgd.size:<12} {sgd_time:<10.4f} {sgd_acc:<10.1f}%")
print(f"{'Deep NN':<20} {deep_params:<12} {deep_time:<10.4f} {deep_acc:<10.1f}%")

print("\nKEY INSIGHTS:")
print("1. All methods can solve XOR with proper hyperparameters")
print("2. Deeper networks have more parameters but similar performance for simple problems")
print("3. SGD is more computationally intensive due to more weight updates")
print("4. For XOR, network depth doesn't provide significant advantage")
print("5. Proper initialization and learning rate are crucial for convergence")