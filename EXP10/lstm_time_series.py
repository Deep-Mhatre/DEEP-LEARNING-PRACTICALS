# Import and setup
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
# Set plotting parameters
sns.set(style="whitegrid", palette="muted", font_scale=1.5)
plt.rcParams['figure.figsize'] = (16, 10)
# Set random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)
# Data
data_time = np.arange(0, 200, 0.1)
sin_values = np.sin(data_time) + np.random.normal(scale=0.5, size=len(data_time))
plt.plot(data_time, sin_values, label='sine (with noise)')
# Data pre-processing
data_full = pd.DataFrame({'sine': sin_values}, index=data_time)
data_full.head()
len_train = int(len(data_full) * 0.8)
len_test = len(data_full) - len_train
train, test = data_full.iloc[:len_train], data_full.iloc[len_train:]
# Function to generate training data
def gen_data(X, y, num_steps=1):
    Xs, ys = [], []
    for i in range(len(X) - num_steps):
        Xs.append(X.iloc[i:i + num_steps].values)
        ys.append(y.iloc[i + num_steps])
    return np.array(Xs), np.array(ys)
num_steps = 10
trainX, trainY = gen_data(train, train['sine'], num_steps)
testX, testY = gen_data(test, test['sine'], num_steps)
# Implementing a sequential model
model = keras.Sequential()
model.add(keras.layers.LSTM(128, input_shape=(trainX.shape[1], trainX.shape[2])))
model.add(keras.layers.Dense(1))
model.compile(loss="mean_squared_error", optimizer=keras.optimizers.Adam(0.001))
# Early stopping callback
early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)
# Model training
history = model.fit(
    trainX,
    trainY,
    epochs=30,
    batch_size=16,
    validation_split=0.1,
    shuffle=False,
    callbacks=[early_stopping]
)
# Evaluation
loss = model.evaluate(testX, testY)
print("Test Loss:", loss)
# Plot training and validation loss
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='validation')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()