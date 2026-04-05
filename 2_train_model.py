

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from pathlib import Path

# ─── Config ───────────────────────────────────────────────────────────────────
DATA_DIR     = "data"
MODEL_PATH   = "tomato_cnn.keras"
IMG_SIZE     = (128, 128)
BATCH_SIZE   = 32
EPOCHS       = 40
LR           = 1e-3
NUM_CLASSES  = 3
CLASSES      = ["ripe", "unripe", "spoil"]
SEED         = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)


# ─── Data generators ──────────────────────────────────────────────────────────
def build_generators():
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )
    val_test_gen = ImageDataGenerator(rescale=1.0 / 255)

    common = dict(target_size=IMG_SIZE, batch_size=BATCH_SIZE,
                  class_mode="categorical", classes=CLASSES, seed=SEED)

    train = train_gen.flow_from_directory(Path(DATA_DIR) / "train", shuffle=True,  **common)
    val   = val_test_gen.flow_from_directory(Path(DATA_DIR) / "val",  shuffle=False, **common)
    test  = val_test_gen.flow_from_directory(Path(DATA_DIR) / "test", shuffle=False, **common)
    return train, val, test


# ─── CNN Architecture ─────────────────────────────────────────────────────────
def build_cnn(input_shape=(128, 128, 3), num_classes=3) -> tf.keras.Model:
    """
    Custom CNN:
        Block 1: Conv(32) → BN → ReLU → Conv(32) → BN → ReLU → MaxPool → Dropout
        Block 2: Conv(64) → BN → ReLU → Conv(64) → BN → ReLU → MaxPool → Dropout
        Block 3: Conv(128)→ BN → ReLU → Conv(128)→ BN → ReLU → MaxPool → Dropout
        Head:    GlobalAvgPool → Dense(256) → BN → ReLU → Dropout → Dense(num_classes, softmax)
    """
    inp = layers.Input(shape=input_shape, name="image_input")

    # Block 1
    x = layers.Conv2D(32, 3, padding="same", use_bias=False, name="conv1a")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False, name="conv1b")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, 3, padding="same", use_bias=False, name="conv2a")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, 3, padding="same", use_bias=False, name="conv2b")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, 3, padding="same", use_bias=False, name="conv3a")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, 3, padding="same", use_bias=False, name="conv3b")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.3)(x)

    # Classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, use_bias=False, name="fc1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return models.Model(inp, out, name="TomatoCNN")


# ─── Training ─────────────────────────────────────────────────────────────────
def train(model: tf.keras.Model, train_gen, val_gen):
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    cb_list = [
        callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_accuracy", save_best_only=True,
            verbose=1, mode="max"
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=8, restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1
        ),
        callbacks.CSVLogger("training_log.csv"),
    ]

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=cb_list,
        verbose=1,
    )
    return history


# ─── Plot training curves ──────────────────────────────────────────────────────
def plot_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy
    ax1.plot(history.history["accuracy"],     label="Train acc")
    ax1.plot(history.history["val_accuracy"], label="Val acc")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(history.history["loss"],     label="Train loss")
    ax2.plot(history.history["val_loss"], label="Val loss")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=120)
    plt.show()
    print("📈 training_curves.png saved.")


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🍅 Tomato CNN — Training")
    print(f"   TensorFlow version : {tf.__version__}")
    print(f"   GPU available      : {len(tf.config.list_physical_devices('GPU')) > 0}")

    train_gen, val_gen, test_gen = build_generators()

    model = build_cnn(input_shape=(*IMG_SIZE, 3), num_classes=NUM_CLASSES)

    history = train(model, train_gen, val_gen)
    plot_history(history)

    # Quick test-set score
    test_loss, test_acc = model.evaluate(test_gen, verbose=0)
    print(f"\n🏆 Test accuracy : {test_acc * 100:.2f}%")
    print(f"   Test loss     : {test_loss:.4f}")
    print(f"\n💾 Best model saved to: {MODEL_PATH}")
    print("▶️  Next: python 3_evaluate.py")
