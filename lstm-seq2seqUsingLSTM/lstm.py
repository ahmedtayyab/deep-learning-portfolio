import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

print("TensorFlow version:", tf.__version__)

# 1. Generate a simple time series (sine wave)
np.random.seed(42)
timesteps = np.linspace(0, 100, 500)
series = np.sin(0.2 * timesteps) + 0.1 * np.random.randn(len(timesteps))

plt.figure()
plt.plot(timesteps, series)
plt.title("Original Time Series")
plt.xlabel("Time")
plt.ylabel("Value")
plt.show()

# 2. Create input-output pairs using a sliding window
window_size = 20  # number of past points used to predict the next
X = []
y = []

for i in range(len(series) - window_size):
    X.append(series[i:i + window_size])
    y.append(series[i + window_size])

X = np.array(X)
y = np.array(y)

# Reshape for LSTM: (samples, timesteps, features)
X = X.reshape((X.shape[0], X.shape[1], 1))

# 3. Train-test split
split_index = int(0.8 * len(X))
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# 4. Build LSTM model
model = Sequential()
model.add(LSTM(50, input_shape=(window_size, 1)))
model.add(Dense(1))

model.summary()

# 5. Compile model
model.compile(optimizer='adam', loss='mse')

# 6. Train model
history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_data=(X_test, y_test),
    verbose=1
)

# 7. Plot training and validation loss
plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.show()

# 8. Predict on test data
y_pred = model.predict(X_test)

# 9. Plot predicted vs actual values
plt.figure()
plt.plot(y_test, label='Actual')
plt.plot(y_pred, label='Predicted')
plt.title("LSTM Prediction: Actual vs Predicted")
plt.xlabel("Time (test index)")
plt.ylabel("Value")
plt.legend()
plt.show()