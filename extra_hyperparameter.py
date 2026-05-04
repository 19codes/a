import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Load dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Normalize
x_train, x_test = x_train / 255.0, x_test / 255.0

# Class names
class_names = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']

# -------- BASE MODEL --------
def create_base_model():
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
        layers.MaxPooling2D((2,2)),

        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),

        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    return model

base_model = create_base_model()
base_model.compile(optimizer='adam',
                   loss='sparse_categorical_crossentropy',
                   metrics=['accuracy'])

history_base = base_model.fit(x_train, y_train, epochs=5,
                             validation_data=(x_test, y_test))

# -------- IMPROVED MODEL --------
def create_improved_model():
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),

        layers.Conv2D(64, (3,3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),

        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    return model

improved_model = create_improved_model()
improved_model.compile(optimizer='adam',
                       loss='sparse_categorical_crossentropy',
                       metrics=['accuracy'])

history_improved = improved_model.fit(x_train, y_train, epochs=5,
                                      validation_data=(x_test, y_test))

# -------- GRAPH COMPARISON --------
plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history_base.history['accuracy'], label='Base Train')
plt.plot(history_base.history['val_accuracy'], label='Base Val')
plt.plot(history_improved.history['accuracy'], label='Improved Train')
plt.plot(history_improved.history['val_accuracy'], label='Improved Val')
plt.title("Accuracy Comparison")
plt.legend()

# Loss
plt.subplot(1,2,2)
plt.plot(history_base.history['loss'], label='Base Train')
plt.plot(history_base.history['val_loss'], label='Base Val')
plt.plot(history_improved.history['loss'], label='Improved Train')
plt.plot(history_improved.history['val_loss'], label='Improved Val')
plt.title("Loss Comparison")
plt.legend()

plt.show()