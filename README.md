# Neural Network From Scratch

A **fully manual implementation of a Multi-Layer Perceptron (MLP)** using only **NumPy**, demonstrating how neural networks learn through **forward propagation, backpropagation, and gradient descent**—without any deep learning frameworks.

This project is ideal for learning and showcasing **core concepts of neural networks** and **how models update parameters from first principles**.

---

## Features

* **Manual Forward & Backward Pass:** Implements layer-wise computation of activations, loss, and gradients.
* **Supports Multiple Activations:** `sigmoid`, `tanh`, and `ReLU` with correct derivatives.
* **Loss Functions:** Mean Squared Error (MSE), Binary Cross-Entropy (BCE), and Categorical Cross-Entropy (CCE).
* **Gradient Checking:** Verifies backpropagation correctness with numerical approximation.
* **Mini Demos Included:**

  * **XOR Problem:** Classic non-linear example solved by the network.
  * **MNIST Subset:** Train on a small subset to illustrate multi-class learning.
  * **Overfit Test:** Tiny dataset to show network can perfectly memorize small data.

---

## Project Structure

```
neural_network_from_scratch/
├── neural_net.py                   # Core MLP class + activation & loss functions
├── demo_xor.py                     # XOR problem demonstration
├── demo_mnist.py                   # MNIST small subset demo
├── utils.py                        # Helper functions for plotting & encoding
├── self_test.py                     # Automated validation tests
├── README.md                        # Project overview & instructions
└── Neural_Network_From_Scratch.ipynb  # Interactive notebook walkthrough
```

---

## Installation

1. Clone the repository:

```bash
git clone <repo-url>
cd neural_network_from_scratch
```

2. Create a virtual environment and install dependencies:

```bash
python -m venv nnfs_env
source nnfs_env/bin/activate      # macOS / Linux
nnfs_env\Scripts\activate.bat     # Windows
pip install numpy matplotlib scikit-learn
```

---

## Usage

### 1. Run demos

* **XOR demo:**

```bash
python demo_xor.py
```

* **MNIST subset demo:**

```bash
python demo_mnist.py
```

### 2. Run self-tests

```bash
python self_test.py
```

This validates:

* Gradient correctness
* XOR learning
* MNIST small subset training
* Tiny dataset overfit
* Parameter updates

---

## Educational Goals

This project is **designed to teach and demonstrate**:

* How activations and derivatives are computed manually.
* How gradients propagate backward through layers.
* How weights and biases are updated during training.
* How a network can solve non-linear problems (XOR).
* How to debug and validate a neural network from scratch.

---

## Notebook

The included `Neural_Network_From_Scratch.ipynb` provides a **step-by-step interactive walkthrough**, covering:

* Theory of forward and backward propagation
* Manual implementation of activations and losses
* Training on XOR and MNIST subsets
* Visualization of learning curves and parameter updates

---

This README makes your project **easy to understand, professionally presented, and highly portfolio-ready**.

