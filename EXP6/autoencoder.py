import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D
from tensorflow.keras.models import Model
from tensorflow.keras.datasets import mnist
import numpy as np
# Load the MNIST dataset and preprocess it
(X_train, _), (X_test, _) = mnist.load_data()
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
X_train = np.reshape(X_train, (len(X_train), 28, 28, 1))
X_test = np.reshape(X_test, (len(X_test), 28, 28, 1))
# Define the autoencoder model
def create_autoencoder(input_shape, compression_factor=16):
 # Encoder
 input_img = Input(shape=input_shape)
 x = Conv2D(32, (3, 3), activation='relu', padding='same')(input_img)
 x = MaxPooling2D((2, 2), padding='same')(x)
 x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
 encoded = MaxPooling2D((2, 2), padding='same')(x)
 
 # Decoder
 x = Conv2D(64, (3, 3), activation='relu', padding='same')(encoded)
 x = UpSampling2D((2, 2))(x)
 x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
 x = UpSampling2D((2, 2))(x)
 decoded = Conv2D(1, (3, 3), activation='sigmoid', padding='same')(x)
 
 # Create the autoencoder model
 autoencoder = Model(input_img, decoded)
 return autoencoder
# Example usage with grayscale images of size (28, 28, 1)
input_shape = (28, 28, 1)
autoencoder = create_autoencoder(input_shape, compression_factor=16)
# Compile the model
autoencoder.compile(optimizer='adam', loss='mean_squared_error')
# Train the autoencoder
autoencoder.fit(X_train, X_train, epochs=10, batch_size=128, validation_data=(X_test, X_test))
# Evaluate the model on test data
score = autoencoder.evaluate(X_test, X_test, verbose=0)
print("Test loss:", score)