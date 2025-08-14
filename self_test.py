"""
self_test.py
Run a series of automated checks to validate that my neural network implementation works end-to-end.
"""

import numpy as np
from neural_net import MLP
from utils import one_hot_encode, plot_loss
from sklearn.datasets import fetch_openml
import time

# -----------------------------
# 1. Gradient Check
# -----------------------------
def gradient_check(self, X, y, epsilon=1e-7, tol=1e-2):
    activations, pre_activations = self.forward(X)
    self.backward(y)  # compute analytical gradients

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
    return True



# -----------------------------
# 2. XOR Test
# -----------------------------
def xor_test():
    X = np.array([[0,0],[0,1],[1,0],[1,1]])
    y = np.array([[0],[1],[1],[0]])

    net = MLP(layer_sizes=[2, 4, 1], activations=["tanh", "sigmoid"], loss="bce", learning_rate=0.1)
    net.fit(X, y, epochs=10000, verbose=False)

    activations, _ = net.forward(X)
    preds = (activations[-1] > 0.5).astype(int)
    return np.array_equal(preds, y)



# -----------------------------
# 3. MNIST Small Test
# -----------------------------
def mnist_test():
    # fetch MNIST without pandas
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)
    X, y = mnist["data"], mnist["target"]
    X = X / 255.0  # normalize
    y = y.astype(int)

    # Use small subset for testing
    X_train, y_train = X[:1000], y[:1000]
    X_test, y_test = X[1000:1100], y[1000:1100]

    # One-hot encode
    y_train_oh = np.zeros((y_train.size, 10))
    y_train_oh[np.arange(y_train.size), y_train] = 1

    y_test_oh = np.zeros((y_test.size, 10))
    y_test_oh[np.arange(y_test.size), y_test] = 1

    net = MLP(layer_sizes=[784,64,10], activations=['relu','sigmoid'], loss='mse', learning_rate=0.1, seed=42)
    net.fit(X_train, y_train_oh, epochs=10, verbose=True)

    preds = np.argmax(net.predict(X_test), axis=1)
    acc = np.mean(preds == y_test)
    print(f"MNIST test subset accuracy: {acc*100:.2f}%")
    return acc

# -----------------------------
# 4. Overfit Tiny Dataset
# -----------------------------
def overfit_test():
    X = np.array([[0,0],[0,1],[1,0],[1,1]])
    y = np.array([[0],[1],[1],[0]])

    net = MLP(layer_sizes=[2, 8, 1], activations=["relu", "sigmoid"], loss="bce", learning_rate=0.1)
    for _ in range(10000):
        net.forward(X)
        net.backward(y)

    preds = (net.predict(X) > 0.5).astype(int)
    return np.array_equal(preds, y)


# -----------------------------
# 5. Parameter Update Test
# -----------------------------
def parameter_update_test():
    X = np.random.randn(5, 3)              
    y = np.random.randint(0, 2, (5, 1))    

    # Make input layer size match X.shape[1] = 3
    net = MLP(layer_sizes=[X.shape[1], 4, 1], activations=["tanh", "sigmoid"], loss="bce", learning_rate=0.1)
    
    # Store initial weights
    initial_weights = [W.copy() for W in net.weights]

    # Forward + backward pass
    net.forward(X)
    net.backward(y)

    # Check if any weight has changed
    updated = any(not np.allclose(initial_weights[i], net.weights[i]) for i in range(len(net.weights)))
    return updated



# -----------------------------
# Run all tests
# -----------------------------
if __name__ == "__main__":
    print("🔍 Running self-validation tests...\n")

    # 1) Gradient Check
    X = np.random.randn(5, 3)
    y = np.random.randint(0, 2, (5, 1))

    net = MLP(layer_sizes=[3, 4, 1], activations=["relu", "sigmoid"], loss="bce")

    # Forward pass is inside gradient_check
    net.forward(X)

    # Call the function
    ok = gradient_check(net, X, y, tol=1e-2)

    print(f"1) Gradient check: {'✅' if ok else '❌'}")

    # 2) XOR Test
    print(f"2) XOR learning: {'✅' if xor_test() else '❌'}")

    # 3) MNIST Small Test
    mnist_result = mnist_test()
    if mnist_result is not None:
        mnist_acc = mnist_result
        print(f"3) MNIST small: {'✅' if mnist_acc else '❌'} (acc={mnist_acc:.2%})")

    # 4) Overfit Test
    print(f"4) Tiny dataset overfit: {'✅' if overfit_test() else '❌'}")

    # 5) Parameter Update Test
    print(f"5) Parameter update: {'✅' if parameter_update_test() else '❌'}")

    print("\n✅ Self-test complete.")