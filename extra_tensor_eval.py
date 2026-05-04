import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

# -----------------------------
# Load and preprocess data
# -----------------------------
dataset = load_iris()
X, Y = dataset.data, dataset.target

scaler = StandardScaler()
X = scaler.fit_transform(X)

x_train, x_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# -----------------------------
# Neural Network Model
# -----------------------------
nn_model = tf.keras.Sequential([
    tf.keras.layers.Dense(100, activation='relu', input_shape=(4,)),
    tf.keras.layers.Dense(3, activation='softmax')
])

nn_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history_nn = nn_model.fit(
    x_train, y_train,
    epochs=50,
    validation_data=(x_test, y_test),
    verbose=0
)

nn_loss, nn_acc = nn_model.evaluate(x_test, y_test, verbose=0)

# -----------------------------
# Logistic Regression Model
# -----------------------------
log_model = tf.keras.Sequential([
    tf.keras.layers.Dense(3, activation='softmax', input_shape=(4,))
])

log_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history_log = log_model.fit(
    x_train, y_train,
    epochs=50,
    validation_data=(x_test, y_test),
    verbose=0
)

log_loss, log_acc = log_model.evaluate(x_test, y_test, verbose=0)

# -----------------------------
# Predictions
# -----------------------------
nn_preds = np.argmax(nn_model.predict(x_test), axis=1)
log_preds = np.argmax(log_model.predict(x_test), axis=1)

# -----------------------------
# Confusion Matrix
# -----------------------------
print("\nNeural Network Confusion Matrix:")
print(confusion_matrix(y_test, nn_preds))

print("\nLogistic Regression Confusion Matrix:")
print(confusion_matrix(y_test, log_preds))

# -----------------------------
# Classification Report
# -----------------------------
print("\nNeural Network Classification Report:")
print(classification_report(y_test, nn_preds))

print("\nLogistic Regression Classification Report:")
print(classification_report(y_test, log_preds))

# -----------------------------
# Accuracy Comparison
# -----------------------------
print(f"\nNeural Network Accuracy: {nn_acc:.4f}")
print(f"Logistic Regression Accuracy: {log_acc:.4f}")

# -----------------------------
# Plot Training Curves
# -----------------------------
plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history_nn.history['accuracy'], label='NN Train')
plt.plot(history_nn.history['val_accuracy'], label='NN Val')
plt.plot(history_log.history['accuracy'], label='Log Train')
plt.plot(history_log.history['val_accuracy'], label='Log Val')
plt.title("Accuracy Comparison")
plt.legend()

# Loss
plt.subplot(1,2,2)
plt.plot(history_nn.history['loss'], label='NN Train')
plt.plot(history_nn.history['val_loss'], label='NN Val')
plt.plot(history_log.history['loss'], label='Log Train')
plt.plot(history_log.history['val_loss'], label='Log Val')
plt.title("Loss Comparison")
plt.legend()

plt.show()