import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Load Dataset (CIFAR-10)
# -----------------------------
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# One-hot encode class labels
y_train_class = tf.keras.utils.to_categorical(y_train, 10)
y_test_class = tf.keras.utils.to_categorical(y_test, 10)

# -----------------------------
# Create dummy bounding boxes
# (full image → [x, y, w, h])
# -----------------------------
def create_bbox_labels(n):
    # center_x, center_y, width, height (normalized)
    return np.tile([0.5, 0.5, 1.0, 1.0], (n, 1))

bbox_train = create_bbox_labels(len(x_train))
bbox_test = create_bbox_labels(len(x_test))

# Combine outputs → [bbox + class]
y_train_final = np.concatenate([bbox_train, y_train_class], axis=1)
y_test_final = np.concatenate([bbox_test, y_test_class], axis=1)

# -----------------------------
# CNN Model
# -----------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),

    # Output: 4 bbox + 10 class = 14
    tf.keras.layers.Dense(14, activation='sigmoid')
])

# -----------------------------
# Custom Loss
# -----------------------------
def detection_loss(y_true, y_pred):
    # Split bbox and class
    bbox_true = y_true[:, :4]
    class_true = y_true[:, 4:]

    bbox_pred = y_pred[:, :4]
    class_pred = y_pred[:, 4:]

    # Bounding box loss (MSE)
    bbox_loss = tf.reduce_mean(tf.square(bbox_true - bbox_pred))

    # Classification loss (categorical crossentropy)
    class_loss = tf.reduce_mean(
        tf.keras.losses.categorical_crossentropy(class_true, class_pred)
    )

    return bbox_loss + class_loss

# Compile
model.compile(
    optimizer='adam',
    loss=detection_loss
)

# -----------------------------
# Train
# -----------------------------
history = model.fit(
    x_train, y_train_final,
    epochs=5,
    batch_size=64,
    validation_data=(x_test, y_test_final)
)

# -----------------------------
# Evaluate
# -----------------------------
preds = model.predict(x_test)

# Extract predictions
bbox_preds = preds[:, :4]
class_preds = np.argmax(preds[:, 4:], axis=1)

# Accuracy (classification)
true_classes = y_test.flatten()
accuracy = np.mean(class_preds == true_classes)

print(f"\nClassification Accuracy: {accuracy:.4f}")

# -----------------------------
# Visualization
# -----------------------------
plt.figure(figsize=(6,6))
for i in range(5):
    plt.subplot(2,3,i+1)
    plt.imshow(x_test[i])
    plt.title(f"Pred: {class_preds[i]}")
    plt.axis("off")
plt.show()
