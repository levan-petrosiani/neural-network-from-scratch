"""
demo_xor.py
-----------
Demo script to train the MLP on the XOR problem.
This shows that the network can learn non-linear relationships.
"""

import numpy as np
from neural_net import MLP
from utils import plot_decision_boundary, plot_loss_curve

# 1. Create XOR dataset
# -------------------------------------------------
# Input features (X)
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# Target labels (y) - XOR truth table
y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# 2. Define network architecture
# -------------------------------------------------
# Architecture: 2 inputs → 4 hidden neurons (tanh) → 1 output (sigmoid)
mlp = MLP(layer_sizes=[2, 4, 1], activation="tanh", seed=42)

# 3. Train the model
# -------------------------------------------------
losses = mlp.fit(X, y, epochs=5000, lr=0.1, verbose=False)

# 4. Evaluate
# -------------------------------------------------
predictions = mlp.predict(X)
predicted_classes = (predictions > 0.5).astype(int)

print("Predictions:", predictions.ravel())
print("Predicted Classes:", predicted_classes.ravel())
print("True Labels:", y.ravel())

# 5. Plot results
# -------------------------------------------------
plot_decision_boundary(lambda x: mlp.predict(x), X, y, title="MLP Decision Boundary on XOR")
plot_loss_curve(losses, title="Training Loss on XOR")
