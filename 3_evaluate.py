

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from pathlib import Path
import random

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH  = "tomato_cnn.keras"
DATA_DIR    = "data"
IMG_SIZE    = (128, 128)
BATCH_SIZE  = 32
CLASSES     = ["ripe", "unripe", "spoil"]   # must match training order
SEED        = 42

random.seed(SEED)
np.random.seed(SEED)


# ─── Load model ───────────────────────────────────────────────────────────────
def load_model():
    print(f"📂 Loading model from {MODEL_PATH} ...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("   Model loaded successfully.\n")
    return model


# ─── Build test generator ─────────────────────────────────────────────────────
def build_test_gen():
    gen = ImageDataGenerator(rescale=1.0 / 255)
    test_gen = gen.flow_from_directory(
        Path(DATA_DIR) / "test",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASSES,
        shuffle=False,
    )
    return test_gen


# ─── Confusion matrix ─────────────────────────────────────────────────────────
def evaluate_model(model, test_gen):
    print("🔍 Running predictions on test set...")
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred       = np.argmax(y_pred_probs, axis=1)
    y_true       = test_gen.classes

    # Classification report
    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=4)
    print("\n📊 Classification Report:\n")
    print(report)

    # Save report to txt
    with open("classification_report.txt", "w") as f:
        f.write(report)
    print("   Saved to classification_report.txt")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix — Test Set", fontsize=13)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()
    print("📉 confusion_matrix.png saved.")

    return y_true, y_pred, y_pred_probs


# ─── Per-class accuracy ───────────────────────────────────────────────────────
def per_class_accuracy(y_true, y_pred):
    print("\n📋 Per-class accuracy:")
    for i, cls in enumerate(CLASSES):
        mask     = y_true == i
        cls_acc  = np.mean(y_pred[mask] == y_true[mask])
        count    = mask.sum()
        print(f"   {cls:>8}: {cls_acc * 100:.2f}%  ({count} samples)")


# ─── Visual sample predictions ────────────────────────────────────────────────
def visualise_predictions(model, n_samples: int = 9):
    """Show a grid of random test images with predicted vs true label."""
    all_images, all_labels = [], []
    for cls in CLASSES:
        folder = Path(DATA_DIR) / "test" / cls
        imgs   = list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg")) + list(folder.glob("*.png"))
        random.shuffle(imgs)
        all_images.extend(imgs[:n_samples // len(CLASSES) + 1])
        all_labels.extend([cls] * len(imgs[:n_samples // len(CLASSES) + 1]))

    combined = list(zip(all_images, all_labels))
    random.shuffle(combined)
    combined = combined[:n_samples]

    cols = 3
    rows = (n_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
    axes = axes.flatten()

    for ax, (img_path, true_cls) in zip(axes, combined):
        # Load & preprocess
        img_arr = load_img(img_path, target_size=IMG_SIZE)
        img_arr = img_to_array(img_arr) / 255.0
        batch   = np.expand_dims(img_arr, 0)

        probs   = model.predict(batch, verbose=0)[0]
        pred_cls = CLASSES[np.argmax(probs)]
        conf     = probs.max() * 100

        color = "green" if pred_cls == true_cls else "red"
        ax.imshow(img_arr)
        ax.set_title(
            f"True: {true_cls}\nPred: {pred_cls} ({conf:.1f}%)",
            fontsize=9, color=color
        )
        ax.axis("off")

    for ax in axes[len(combined):]:
        ax.axis("off")

    plt.suptitle("Sample predictions (green = correct, red = wrong)", fontsize=11)
    plt.tight_layout()
    plt.savefig("sample_predictions.png", dpi=130)
    plt.show()
    print("🖼️  sample_predictions.png saved.")


# ─── Single image inference helper ────────────────────────────────────────────
def predict_single(model, image_path: str) -> dict:
    """Predict class for a single image. Returns dict with class and confidence."""
    img   = load_img(image_path, target_size=IMG_SIZE)
    arr   = img_to_array(img) / 255.0
    batch = np.expand_dims(arr, 0)
    probs = model.predict(batch, verbose=0)[0]

    result = {cls: float(probs[i]) for i, cls in enumerate(CLASSES)}
    pred   = CLASSES[np.argmax(probs)]
    conf   = float(probs.max())

    print(f"\n🍅 Image : {image_path}")
    print(f"   Prediction : {pred} ({conf * 100:.2f}%)")
    for cls, p in result.items():
        bar = "█" * int(p * 20)
        print(f"   {cls:>8}  {bar:<20}  {p * 100:.2f}%")
    return {"prediction": pred, "confidence": conf, "probabilities": result}


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model    = load_model()
    test_gen = build_test_gen()

    y_true, y_pred, y_pred_probs = evaluate_model(model, test_gen)
    per_class_accuracy(y_true, y_pred)
    visualise_predictions(model, n_samples=9)

    # Uncomment to test a single image:
    # predict_single(model, "path/to/your/tomato.jpg")

    print("\n✅ Evaluation complete!")
