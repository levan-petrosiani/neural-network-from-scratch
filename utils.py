"""
utils.py
--------
Helper functions for plotting and visualization.
"""

import numpy as np
import matplotlib.pyplot as plt

def plot_loss(loss_history, title="Loss over time"):
    plt.plot(loss_history)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.show()

def one_hot_encode(y, num_classes):
    """
    Convert integer class labels into one-hot encoded matrix.
    Example: y=[2,0,1], num_classes=3 → [[0,0,1],[1,0,0],[0,1,0]]
    """
    y = np.array(y).flatten()
    one_hot = np.zeros((y.size, num_classes))
    one_hot[np.arange(y.size), y] = 1
    return one_hot


def plot_loss_curve(losses, title="Loss Curve"):
    """
    Plots the loss over training epochs.
    
    Args:
        losses (list): Loss values per epoch.
        title (str): Plot title.
    """
    plt.figure(figsize=(6, 4))
    plt.plot(losses, label="Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.show()


def plot_decision_boundary(predict_func, X, y, title="Decision Boundary", resolution=0.01):
    """
    Plots the decision boundary for a classifier in 2D.
    
    Args:
        predict_func (callable): Function that takes X and returns predictions (0-1).
        X (ndarray): Input data points, shape (n_samples, 2).
        y (ndarray): Binary target labels, shape (n_samples, 1).
        title (str): Plot title.
        resolution (float): Step size for mesh grid.
    """
    # Setup grid for background
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, resolution),
        np.arange(y_min, y_max, resolution)
    )

    # Predict over grid
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = predict_func(grid_points)
    Z = (Z > 0.5).astype(int)  # Binary classification threshold
    Z = Z.reshape(xx.shape)

    # Plot contour + training points
    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, Z, alpha=0.4, cmap=plt.cm.coolwarm)
    plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), edgecolor="k", cmap=plt.cm.coolwarm, s=80)
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.show()
