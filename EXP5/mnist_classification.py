import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.datasets import mnist
import numpy as np
# Load the MNIST dataset and preprocess it
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train, X_test = X_train / 255.0, X_test / 255.0
# Define the model architecture
def create_model():
 model = Sequential()
 model.add(Flatten(input_shape=(28, 28))) # Flatten the 28x28 image into a 1D array
 model.add(Dense(64, activation='relu'))
 model.add(Dense(128, activation='relu'))
 model.add(Dense(10, activation='softmax')) # Output layer with 10 classes (0-9 digits)
 return model
# Compile the model
model = create_model()
model.compile(optimizer=Adam(learning_rate=0.001),
 loss=SparseCategoricalCrossentropy(from_logits=True),
 metrics=["accuracy"])
# Train the model
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1)
# Evaluate the model on the test set
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test loss: {loss:.4f}, Test accuracy: {accuracy:.4f}")