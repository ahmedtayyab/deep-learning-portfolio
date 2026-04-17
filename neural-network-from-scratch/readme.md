# Neural Network from Scratch - Assignment 1

## Overview

This assignment implements a **deep neural network from scratch** using NumPy, without relying on high-level deep learning frameworks like TensorFlow or PyTorch. The implementation demonstrates core machine learning concepts including forward propagation, backpropagation, and gradient descent optimization.

## Objectives

- Build a neural network from first principles
- Implement activation functions (Sigmoid and ReLU)
- Understand forward and backward propagation
- Apply gradient descent to train the network
- Classify non-linearly separable data (Moon dataset)

## Project Structure

```
22F--8817_A1.ipynb          # Main jupyter notebook with full implementation
readme.md                    # This file
```

## Key Components

### 1. **Activation Functions**

- **Sigmoid**: Maps outputs to (0, 1) range; used in output layer for binary classification
  - Formula: $\sigma(z) = \frac{1}{1 + e^{-z}}$
  
- **ReLU**: Returns max(0, z); used in hidden layers for non-linearity
  - Formula: $\text{ReLU}(z) = \max(0, z)$

### 2. **Neural Network Architecture**

The network is structured with the following layers:
- **Input layer**: 2 neurons (2D features)
- **Hidden layer 1**: 20 neurons with ReLU activation
- **Hidden layer 2**: 10 neurons with ReLU activation
- **Output layer**: 1 neuron with Sigmoid activation (binary classification)

### 3. **Core Methods**

#### Forward Pass
- Computes predictions: $Z = W \cdot A + b$, $A = \text{activation}(Z)$
- Caches intermediate values for backpropagation

#### Loss Function
- Binary Cross-Entropy: $L = -\frac{1}{m}\sum [y \log(a) + (1-y) \log(1-a)]$

#### Backward Pass
- Calculates gradients using the chain rule
- Determines how to update weights and biases

#### Parameter Updates
- Gradient descent: $W = W - \alpha \cdot \nabla W$

### 4. **Dataset**

- **Moon Dataset**: Two interleaving half-moons (200 samples)
- Non-linearly separable; requires multi-layer network to classify
- Demonstrates network's ability to learn complex decision boundaries

## Results

The trained network achieves:
- **Training Accuracy**: 95%+ on the Moon dataset
- **Smooth Decision Boundary**: Successfully learns the curved separation between classes
- **Stable Loss Convergence**: Loss decreases smoothly over 8000 epochs

## Visualization

The notebook generates three key plots:

1. **Dataset Plot**: Shows the two moon-shaped classes
2. **Training Loss Curve**: Demonstrates learning progress over epochs
3. **Decision Boundary**: Illustrates the learned non-linear separation pattern

## Running the Code

### Prerequisites
```
numpy
matplotlib
scikit-learn
```

### Execution
1. Open `22F--8817_A1.ipynb` in Jupyter Notebook
2. Run all cells sequentially to:
   - Generate the dataset
   - Initialize and train the network
   - Visualize results

## Key Learning Points

1. **Backpropagation**: How gradients flow backward through the network
2. **Activation Functions**: Why different activations are needed for different layers
3. **Weight Initialization**: He initialization improves training stability with ReLU
4. **Numerical Stability**: Clipping probabilities prevents log(0) errors
5. **Non-linear Decision Boundaries**: Deep networks learn complex patterns that linear models cannot

## Discussion

### Observations
- The network successfully learns to separate non-linearly distributed data
- Training progression is smooth with appropriate learning rate (0.1)
- The decision boundary closely matches the natural structure of the data

### Challenges Addressed
- Numerical stability with probability clipping
- Appropriate learning rate selection
- Network architecture design for the problem complexity
- Prevention of overfitting through proper regularization

## Hyperparameters

- **Learning Rate**: 0.1
- **Epochs**: 8000
- **Batch Type**: Full batch (all 200 samples per iteration)
- **Weight Initialization**: He initialization for ReLU layers

## References

- Forward propagation and backpropagation mechanics
- Binary cross-entropy loss for classification
- Activation function derivatives for gradient computation
- Scikit-learn Moon dataset for testing non-linear separability
