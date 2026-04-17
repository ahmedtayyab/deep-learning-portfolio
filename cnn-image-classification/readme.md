# CNN Image Classification - SVHN Dataset

This project implements and analyzes a Convolutional Neural Network (CNN) for multi-digit recognition using the Street View House Numbers (SVHN) dataset.

## Project Overview

The project consists of two main components:
- **Q11**: CNN training and evaluation
- **Q12**: Feature visualization and interpretation

---

## Q11: CNN Training & Evaluation

### Purpose
Train a simple CNN model on the SVHN dataset to classify single digits (0-9) and evaluate its performance.

### Dataset
- **Dataset**: SVHN (Street View House Numbers)
- **Input Size**: 3-channel RGB images resized to 32×32 pixels
- **Classes**: 10 digit classes (0-9)
- **Normalization**: Mean=0.5, Std=0.5

### Model Architecture

```
SimpleCNN
├── Conv1: 3 input channels → 16 filters (3×3 kernel, padding=1)
├── ReLU Activation
├── Conv2: 16 input channels → 32 filters (3×3 kernel, padding=1)
├── ReLU Activation
├── MaxPool2d: 2×2 pooling (stride=2)
└── FC1: 8192 neurons → 10 output classes
```

**Architecture Details:**
- **Convolutional Layers**: Use 3×3 kernels with padding=1 to maintain spatial dimensions during convolution
- **MaxPooling**: 2×2 pooling with stride=2 reduces feature map size from 32×32 → 16×16
- **Fully Connected Layer**: Flattens 32 feature maps of 16×16 pixels into 8192 input neurons

### Training Configuration
- **Loss Function**: Cross Entropy Loss
- **Optimizer**: Adam (learning rate = 0.001)
- **Batch Size**: 64
- **Epochs**: 10
- **Device**: GPU (if available) or CPU

### Workflow

1. **Data Loading**: Downloads and preprocesses SVHN dataset with normalization
2. **Model Definition**: Creates SimpleCNN architecture
3. **Training Loop**: 
   - Forward pass with image batches
   - Backpropagation to compute gradients
   - Parameter updates via Adam optimizer
   - Tracks training loss and accuracy
4. **Validation**: Evaluates on test set after each epoch
5. **Performance Visualization**:
   - Training loss curve across epochs
   - Train/validation accuracy comparison
   - Confusion matrix on test set

### Outputs
- Training metrics (loss, accuracy) printed per epoch
- Loss vs Epochs plot
- Accuracy curves (train vs validation)
- Confusion matrix showing per-class performance

### Key Insights
- Padding=1 preserves edge information and prevents feature loss at image borders
- Stride=1 in convolutions enables detailed feature extraction
- MaxPooling reduces spatial dimensions while retaining important features
- Early layers capture low-level features, later layers capture class-relevant patterns

---

## Q12: Feature Visualization & Interpretation

### Purpose
Analyze and visualize what features the trained CNN has learned at different layers to gain insight into the model's decision-making process.

### Workflow

#### 1. Model Loading
- Loads the same SimpleCNN architecture from Q11
- Sets model to evaluation mode (`model.eval()`)

#### 2. Input Image Display
- Loads a single test sample from SVHN
- Displays the original 32×32 RGB image with title

#### 3. Feature Map Extraction
Extracts activations from both convolutional layers:
- **Layer 1 Output (feat1)**: Shape [1, 16, 32, 32]
  - 16 feature maps of size 32×32 pixels
- **Layer 2 Output (feat2)**: Shape [1, 32, 16, 16]
  - 32 feature maps of size 16×16 pixels (after pooling)

#### 4. Feature Map Visualization
Visualizes learned representations:
- **Conv1 Visualization**: Shows 8 feature maps representing edges and basic patterns
  - Detects simple features like edges, lines, and color contrasts
- **Conv2 Visualization**: Shows 8 feature maps representing textures and patterns
  - Captures more complex features built from Conv1 outputs

#### 5. Learned Filter Visualization
Visualizes the actual learned weights in convolutional layers:
- **Conv1 Filters**: Display 8 filters with 3 RGB channels
  - Rendered as RGB images showing color gradient patterns
  - Early layer filters respond to RGB gradients and basic color features
- **Conv2 Filters**: Display 8 filters averaging multi-channel inputs
  - Rendered as grayscale patterns
  - Composite patterns from aggregating Conv1 feature maps

### Outputs
- Original input image
- Feature maps from Conv1 layer
- Feature maps from Conv2 layer
- Learned filters from Conv1 layer
- Learned filters from Conv2 layer
- Interpretation summary

### Feature Hierarchy Interpretation

| Layer | Input Channels | Output Channels | Features Detected |
|-------|---|---|---|
| **Conv1** | 3 (RGB) | 16 | Edges, lines, color contrasts |
| **Conv2** | 16 | 32 | Textures, curved patterns, digit parts |

**Progressive Abstraction:**
1. **Layer 1**: Basic edge and color detection responding to pixel-level patterns
2. **Layer 2**: Higher-level feature composition combining Conv1 outputs
3. **Spatial Compression**: Each pooling reduces spatial dimensions while concentrating relevant features

### Why Visualization Matters
- **Model Interpretability**: Understand what patterns the network learned
- **Feature Hierarchy**: See how simple features combine into complex patterns
- **Debugging**: Identify if model learns meaningful features vs. random patterns
- **Domain Understanding**: Validate that Conv1 learns digit-relevant features

---

## How to Run

### Prerequisites
```bash
pip install torch torchvision matplotlib scikit-learn numpy
```

### Execution
```bash
# Train model and evaluate
python q11.py

# Visualize features (requires trained model from Q11)
python q12.py
```

### Notes
- First run will download SVHN dataset (~500 MB)
- GPU recommended for faster training (CUDA support detected automatically)
- Q12 should be run after Q11 to visualize the trained model

---

## Key Concepts

### Convolutional Layers
Slide filters across the image to detect local patterns. Each filter learns to respond to specific features.

### Feature Maps
Output of convolutional layers showing where specific features are detected in the image.

### MaxPooling
Downsamples feature maps to reduce computational cost and provide translation invariance.

### Fully Connected Layer
Maps learned features to class probabilities for final classification.

### Feature Hierarchy
Lower layers learn simple features → Higher layers learn complex features formed from combinations of simpler ones.

---

## Results Summary

The CNN learns a hierarchical representation of digit images:
- **Conv1**: Detects basic visual elements (edges, corners, textures)
- **Conv2**: Combines Conv1 features into more complex patterns (digit strokes, curves)
- **Results**: Achieves reasonable accuracy on SVHN dataset with interpretable learned features

---

## Project Structure
```
cnn-image-classification/
├── q11.py           # Training and evaluation script
├── q12.py           # Feature visualization script
├── README.md        # This file
└── data/            # SVHN dataset (auto-downloaded)
```
