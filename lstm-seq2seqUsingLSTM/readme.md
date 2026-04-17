# LSTM Sequence-to-Sequence Models

This repository contains two implementations demonstrating LSTM (Long Short-Term Memory) neural networks for different sequence modeling tasks.

## 📁 Files Overview

### 1. **lstm.py** – Time Series Prediction with LSTM

A foundational LSTM implementation that predicts the next value in a time series.

#### Purpose
- Demonstrates basic LSTM architecture for univariate time series forecasting
- Predicts future values in a sine wave signal with noise

#### How it Works
1. **Data Generation**: Creates a synthetic sine wave time series (500 points)
2. **Sliding Window**: Transforms the time series into input-output pairs using a window size of 20 timesteps
3. **Train-Test Split**: 80% training, 20% testing
4. **Model Architecture**:
   - LSTM layer: 50 units to capture temporal dependencies
   - Dense output layer: 1 neuron for single-value prediction
5. **Training**: 30 epochs with batch size of 32
6. **Evaluation**: Visualizes predicted vs actual values on test data

#### Key Features
- Simple and interpretable architecture
- Demonstrates sliding window technique for time series
- Includes loss tracking and prediction visualization

#### Expected Output
- Original time series plot
- Training/validation loss curves
- Actual vs predicted values on test set

---

### 2. **seq2seqUsingLSTM.py** – Sequence-to-Sequence LSTM (Encoder-Decoder)

An advanced LSTM implementation using the encoder-decoder architecture for sequence transformation.

#### Purpose
- Demonstrates seq2seq architecture with LSTM encoder and decoder
- Transforms input sequences into target sequences (pattern shifting)
- Foundation for machine translation, text summarization, and other seq2seq tasks

#### How it Works
1. **Data Generation**: Creates simple numerical sequences where target is input shifted by +1
   - Example: `[1,2,3,4,5]` → `[2,3,4,5,6]`
   - Generates 49 sample sequences of length 5

2. **Normalization & Reshaping**: 
   - Normalizes values to [0,1] range
   - Reshapes for LSTM (samples, timesteps, features)

3. **Train-Test Split**: 80% training, 20% testing

4. **Model Architecture** (Encoder-Decoder):
   - **Encoder**: LSTM layer (128 units, latent dimension)
     - Processes input sequence and produces context vector (hidden & cell states)
   - **Decoder**: LSTM layer (128 units) with RepeatVector
     - Receives context vector as initial state
     - Generates output sequence of same length as input
   - **Output Layer**: TimeDistributed Dense layer for per-timestep predictions

5. **Training**: 30 epochs with batch size of 16

6. **Evaluation**: 
   - Compares predicted sequences vs target sequences
   - Denormalizes outputs for human-readable results
   - Visualizes predictions side-by-side with ground truth

#### Key Features
- **Encoder-Decoder Pattern**: Separates input encoding from output decoding
- **Context Vector**: Hidden states carry information from encoder to decoder
- **Flexible Sequence Length**: Can handle variable-length sequences (with modifications)
- **Loss Tracking**: Monitors training and validation performance

#### Expected Output
- Example input and target sequence visualization
- Training/validation loss curves
- Sample predictions with denormalized values
- Actual vs predicted sequence comparison

---

## 🔧 Requirements

```
numpy
matplotlib
tensorflow
```

## 🚀 Usage

Run either script from the command line:

```bash
python lstm.py
```

or

```bash
python seq2seqUsingLSTM.py
```

Both scripts will display plots showing the model performance and predictions.

---

## 📊 Key Differences

| Aspect | lstm.py | seq2seqUsingLSTM.py |
|--------|---------|-------------------|
| **Task** | Single-value prediction | Sequence-to-sequence mapping |
| **Input** | 20 timesteps → 1 value | Sequence → Sequence |
| **Architecture** | Single LSTM + Dense | Encoder-Decoder (2 LSTMs) |
| **Complexity** | Beginner-friendly | Intermediate |
| **Applications** | Stock forecasting, weather | Machine translation, NMT |

---

## 💡 Learning Outcomes

- **lstm.py**: Understand LSTM basics, sliding window technique, and time series prediction
- **seq2seqUsingLSTM.py**: Learn encoder-decoder paradigm, context vectors, and sequence transformation

