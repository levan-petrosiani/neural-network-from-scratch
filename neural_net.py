import numpy as np

# -----------------------------
# Activation functions & derivatives
# -----------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)

def tanh(z):
    return np.tanh(z)

def tanh_derivative(z):
    return 1 - np.tanh(z) ** 2

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

ACTIVATIONS = {
    'sigmoid': (sigmoid, sigmoid_derivative),
    'tanh': (tanh, tanh_derivative),
    'relu': (relu, relu_derivative)
}

# -----------------------------
# Loss functions & derivatives
# -----------------------------
def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def mse_loss_derivative(y_true, y_pred):
    return (y_pred - y_true) / y_true.shape[0]

def bce_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def bce_loss_derivative(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return (y_pred - y_true) / (y_pred * (1 - y_pred) * y_true.shape[0])

def categorical_crossentropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

def categorical_crossentropy_derivative(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -y_true / y_pred / y_true.shape[0]

# -----------------------------
# MLP Class
# -----------------------------
class MLP:
    def __init__(self, layer_sizes, activations, loss="mse", learning_rate=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)
        
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.activations = [ACTIVATIONS[name] for name in activations]
        self.loss_name = loss.lower()

        # Map loss functions
        self.loss_fn = {
            "mse": mse_loss,
            "bce": bce_loss,
            "cce": categorical_crossentropy
        }[self.loss_name]

        self.loss_deriv_fn = {
            "mse": mse_loss_derivative,
            "bce": bce_loss_derivative,
            "cce": categorical_crossentropy_derivative
        }[self.loss_name]

        # Initialize weights & biases
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            W = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(W)
            self.biases.append(b)

    # -----------------------------
    # Forward pass
    # -----------------------------
    def forward(self, X):
        self._last_X = X
        self._last_activations = [X]
        self._last_pre_activations = []

        a = X
        for W, b, (act, _) in zip(self.weights, self.biases, self.activations):
            z = a @ W + b
            a = act(z)
            self._last_pre_activations.append(z)
            self._last_activations.append(a)

        return self._last_activations, self._last_pre_activations

    # -----------------------------
    # Backward pass
    # -----------------------------
    def backward(self, y):
        activations = self._last_activations
        pre_activations = self._last_pre_activations

        grad_W = [np.zeros_like(W) for W in self.weights]
        grad_b = [np.zeros_like(b) for b in self.biases]

        delta = self.loss_deriv_fn(y, activations[-1])

        for i in reversed(range(len(self.weights))):
            act_deriv = self.activations[i][1](pre_activations[i])
            delta = delta * act_deriv
            grad_W[i] = activations[i].T @ delta
            grad_b[i] = np.sum(delta, axis=0, keepdims=True)
            if i != 0:
                delta = delta @ self.weights[i].T

        # Store gradients
        self._grad_W = grad_W
        self._grad_b = grad_b

        # Update weights
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * grad_W[i]
            self.biases[i] -= self.learning_rate * grad_b[i]

    # -----------------------------
    # Fit
    # -----------------------------
    def fit(self, X, y, epochs=1000, verbose=True):
        for epoch in range(epochs):
            self.forward(X)
            self.backward(y)
            if verbose and (epoch+1) % (epochs // 10) == 0:
                loss = self.loss_fn(y, self._last_activations[-1])
                print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.6f}")

    # -----------------------------
    # Predict
    # -----------------------------
    def predict(self, X):
        activations, _ = self.forward(X)
        return activations[-1]

    # -----------------------------
    # Gradient check
    # -----------------------------
    def gradient_check(self, X, y, epsilon=1e-7, tol=1e-5):
        self.forward(X)
        self.backward(y)  # analytical gradients

        for l in range(len(self.weights)):
            W = self.weights[l]
            for i in range(W.shape[0]):
                for j in range(W.shape[1]):
                    W_plus = W.copy()
                    W_minus = W.copy()
                    W_plus[i, j] += epsilon
                    W_minus[i, j] -= epsilon

                    self.weights[l] = W_plus
                    loss_plus = self.loss_fn(y, self.forward(X)[0][-1])
                    self.weights[l] = W_minus
                    loss_minus = self.loss_fn(y, self.forward(X)[0][-1])
                    self.weights[l] = W  # reset

                    grad_approx = (loss_plus - loss_minus) / (2 * epsilon)
                    grad_backprop = self._grad_W[l][i, j]

                    if abs(grad_approx - grad_backprop) > tol:
                        print(f"Gradient mismatch at layer {l}, W[{i},{j}]: approx={grad_approx}, backprop={grad_backprop}")
                        return
        print("Gradient check passed!")
