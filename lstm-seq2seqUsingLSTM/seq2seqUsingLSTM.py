# Q11 – Sequence-to-Sequence LSTM (Encoder–Decoder)

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense, RepeatVector, TimeDistributed
from tensorflow.keras.models import Model

print("TensorFlow version:", tf.__version__)

# 1. Data Generation

# We will create sequences like:
# input:  [1, 2, 3, 4, 5]   -> target: [2, 3, 4, 5, 6]
# input:  [2, 3, 4, 5, 6]   -> target: [3, 4, 5, 6, 7]
# etc.

seq_length = 5
max_start = 50  # how many sequences

inputs = []
targets = []

for start in range(1, max_start):

    inp_seq = np.arange(start, start + seq_length)
    tgt_seq = inp_seq + 1  # shifted by +1

    inputs.append(inp_seq)
    targets.append(tgt_seq)

inputs = np.array(inputs)   # shape: (samples, seq_length)
targets = np.array(targets) # shape: (samples, seq_length)

print("Example input sequence:", inputs[0])
print("Example target sequence:", targets[0])

# 2. Normalize and reshape for LSTM
# Simple normalization to [0,1]
inputs_norm = inputs / (max_start + seq_length)
targets_norm = targets / (max_start + seq_length)

# LSTM expects shape (samples, timesteps, features)
X = inputs_norm.reshape((inputs_norm.shape[0], inputs_norm.shape[1], 1))
y = targets_norm.reshape((targets_norm.shape[0], targets_norm.shape[1], 1))

# Train-test split
split_index = int(0.8 * len(X))
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# 3. Visualize one example

plt.figure()
plt.plot(inputs[0], label='Input sequence')
plt.plot(targets[0], label='Target sequence')
plt.title("Example Input and Target Sequence")
plt.xlabel("Time step")
plt.ylabel("Value")
plt.legend()
plt.show()

# 4. Model Construction – Encoder–Decoder with LSTM

latent_dim = 128

# Encoder
encoder_inputs = Input(shape=(seq_length, 1))
encoder_lstm = LSTM(latent_dim, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(encoder_inputs)
encoder_states = [state_h, state_c]

# Decoder
decoder_inputs = RepeatVector(seq_length)(encoder_outputs)
decoder_lstm = LSTM(latent_dim, return_sequences=True)
decoder_outputs = decoder_lstm(decoder_inputs, initial_state=encoder_states)

# TimeDistributed Dense layer
decoder_dense = TimeDistributed(Dense(1))
decoder_outputs = decoder_dense(decoder_outputs)

model = Model(encoder_inputs, decoder_outputs)

model.summary()

# 5. Model Compilation and Training

model.compile(optimizer='adam', loss='mse')

history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=16,
    validation_data=(X_test, y_test),
    verbose=1
)

# Plot training loss
plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Training and Validation Loss (Seq2Seq)")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.show()

# 6. Model Evaluation and Results

# Predict on test data
y_pred = model.predict(X_test)

# Denormalize
denom = (max_start + seq_length)
y_test_denorm = y_test * denom
y_pred_denorm = y_pred * denom
X_test_denorm = X_test * denom

# Show first example
idx = 0
input_example = X_test_denorm[idx].flatten()
target_example = y_test_denorm[idx].flatten()
pred_example = y_pred_denorm[idx].flatten()

print("Input sequence:      ", np.round(input_example, 2))
print("Target sequence:     ", np.round(target_example, 2))
print("Predicted sequence:  ", np.round(pred_example, 2))

# Plot predicted vs actual
plt.figure()
plt.plot(target_example, marker='o', label='Actual target')
plt.plot(pred_example, marker='x', label='Predicted')

plt.title("Seq2Seq LSTM: Actual vs Predicted Sequence")
plt.xlabel("Time step")
plt.ylabel("Value")
plt.legend()
plt.show()