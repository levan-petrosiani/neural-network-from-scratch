"""
demo_mnist.py
-------------
Train the scratch-built MLP on the MNIST digits dataset.
"""

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from neural_net import MLP
from utils import plot_loss_curve

# 1. Load MNIST dataset
# -------------------------------------------------
print("Downloading MNIST (may take a minute the first time)...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X, y = mnist['data'], mnist['target'].astype(int)

# Normalize pixel values (0-1)
X = X / 255.0

# One-hot encode labels
encoder = OneHotEncoder(sparse_output=False)
y_onehot = encoder.fit_transform(y.reshape(-1, 1))

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42
)

# 2. Define network architecture
# -------------------------------------------------
# Architecture: 784 → 64 → 32 → 10
mlp = MLP(layer_sizes=[784, 64, 32, 10], activation="relu", seed=42)

# 3. Train the model
# -------------------------------------------------
print("Training model...")
losses = mlp.fit(X_train, y_train, epochs=20, lr=0.01, verbose=True)

# 4. Plot training loss
# -------------------------------------------------
plot_loss_curve(losses, title="Training Loss on MNIST")

# 5. Evaluate accuracy
# -------------------------------------------------
predictions = mlp.predict(X_test)  # Probabilities
predicted_classes = np.argmax(predictions, axis=1)
true_classes = np.argmax(y_test, axis=1)

accuracy = np.mean(predicted_classes == true_classes)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
