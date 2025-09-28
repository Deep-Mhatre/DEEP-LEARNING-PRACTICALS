# import and setup
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pandas as pd
import seaborn as sns
from pylab import rcParams
import matplotlib.pyplot as plt
from matplotlib import rc

sns.set(style="whitegrid", palette="muted", font_scale=1.5)
rcParams['figure.figsize'] = 16, 10

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# data
data_time = np.arange(0, 200, 0.1)
sin_values = np.sin(data_time) + np.random.normal(scale=0.5, size=len(data_time))
plt.plot(data_time, sin_values, label='sine (with noise)')

# data pre-processing
data_full = pd.DataFrame(dict(sine=sin_values), index=data_time, columns=['sine'])
data_full.head()

len_train = int(len(data_full) * 0.8)
len_test = len(data_full) - len_train
train, test = data_full.iloc[0:len_train], data_full.iloc[len_train:len(data_full)]

def gen_data(data, num_steps=1):
    X, y = [], []
    for i in range(len(data) - num_steps):
        X.append(data[i:i+num_steps])
        y.append(data[i+num_steps])
    return np.array(X), np.array(y)

# Parameters
num_steps = 10  # sequence length

# Prepare training data
train_data = train['sine'].values
test_data = test['sine'].values

X_train, y_train = gen_data(train_data, num_steps)
X_test, y_test = gen_data(test_data, num_steps)

# Reshape for LSTM (samples, time steps, features)
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# Build LSTM model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(num_steps, 1)),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(25),
    Dense(1)
])

model.compile(optimizer='adam', loss='mean_squared_error')

# Train the model
history = model.fit(X_train, y_train, 
                   epochs=100, 
                   batch_size=32, 
                   validation_data=(X_test, y_test),
                   verbose=1)

# Make predictions
train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

# Plot results
plt.figure(figsize=(16, 10))

# Plot training data
plt.subplot(2, 1, 1)
plt.plot(train.index[num_steps:], y_train, label='Actual Train')
plt.plot(train.index[num_steps:], train_predictions, label='Predicted Train')
plt.title('Training Data - Actual vs Predicted')
plt.legend()

# Plot test data
plt.subplot(2, 1, 2)
plt.plot(test.index[num_steps:], y_test, label='Actual Test')
plt.plot(test.index[num_steps:], test_predictions, label='Predicted Test')
plt.title('Test Data - Actual vs Predicted')
plt.legend()

plt.tight_layout()
plt.show()

# Calculate and print metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error

train_mse = mean_squared_error(y_train, train_predictions)
test_mse = mean_squared_error(y_test, test_predictions)
train_mae = mean_absolute_error(y_train, train_predictions)
test_mae = mean_absolute_error(y_test, test_predictions)

print(f"Training MSE: {train_mse:.4f}")
print(f"Test MSE: {test_mse:.4f}")
print(f"Training MAE: {train_mae:.4f}")
print(f"Test MAE: {test_mae:.4f}")