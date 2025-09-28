# Deep Learning Experiments

This repository contains various deep learning experiments and implementations using Python, TensorFlow/Keras, and PyTorch.

## Project Structure

### EXP4 - Basic Multi-Layer Perceptron (MLP)
- `mlp_xor.py` - Simple MLP implementation for XOR problem
- `mlp_sgd_xor.py` - SGD version of MLP with improvements
- `dnn_xor.py` - Deep Neural Network (3-layer) implementation

### EXP5 - Neural Network Regression
- `neural_network_regression.py` - Basic neural network for regression tasks
- `mnist_classification.py` - MNIST digit classification using TensorFlow/Keras

### EXP6 - Autoencoders
- `autoencoder.py` - Basic autoencoder implementation for MNIST

### EXP7 - Denoising Autoencoders
- `denoising_autoencoder.py` - Autoencoder for image denoising with noise injection

### EXP8 - Convolutional Neural Networks (CNN)
- `cnn_mnist.py` - CNN implementation for MNIST classification with visualization

### EXP9 - Advanced CNN
- `cnn_model.py` - Complete CNN model with data preprocessing and evaluation

### EXP10 - Time Series Prediction with LSTM
- `time_series_lstm.py` - Basic LSTM setup for time series (incomplete)
- `lstm_time_series.py` - Complete LSTM implementation for sine wave prediction

### EXP11 - Recurrent Neural Networks (RNN/GRU)
- `gru_scratch.py` - GRU implementation from scratch using PyTorch

### EXP12 - Sequence-to-Sequence Models
- `seq2seq_model.py` - Encoder-decoder architecture for sequence generation

## Key Features

- **Multiple Architectures**: MLP, CNN, RNN, LSTM, GRU, Autoencoder, Seq2Seq
- **Different Frameworks**: TensorFlow/Keras and PyTorch implementations
- **Various Problems**: Classification (XOR, MNIST), Regression, Time Series, Denoising
- **From Scratch Implementations**: Custom GRU and MLP implementations
- **Complete Workflows**: Data preprocessing, training, evaluation, and visualization

## Requirements

```python
tensorflow>=2.0
torch>=1.9.0
numpy
pandas
matplotlib
seaborn
scikit-learn
```

## Usage

Each experiment can be run independently:

```bash
# Navigate to specific experiment folder
cd EXP10
python lstm_time_series.py

# Or run from main directory
python EXP8/cnn_mnist.py
```

## Results Summary

- **XOR Problem**: Successfully solved with MLP (100% accuracy)
- **MNIST Classification**: 98.7% test accuracy with CNN
- **Time Series**: LSTM successfully predicts sine wave patterns
- **Autoencoders**: Effective image reconstruction and denoising
- **GRU**: Working implementation with proper forward propagation

## Author

Created as part of deep learning coursework and experimentation.