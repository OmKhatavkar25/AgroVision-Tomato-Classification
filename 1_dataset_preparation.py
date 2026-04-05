

import os
import shutil
import random
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─── Config ───────────────────────────────────────────────────────────────────
DATASET_DIR   = "dataset"          # raw images root
OUTPUT_DIR    = "data"             # processed split output
IMG_SIZE      = (128, 128)         # resize target
TRAIN_RATIO   = 0.70
VAL_RATIO     = 0.15
TEST_RATIO    = 0.15               # must sum to 1.0
SEED          = 42
CLASSES       = ["ripe", "unripe", "spoil"]

random.seed(SEED)
np.random.seed(SEED)


# ─── Step 1: Validate raw dataset ─────────────────────────────────────────────
def validate_dataset(dataset_dir: str) -> dict:
    """Check that all class folders exist and count images."""
    counts = {}
    print("\n📁 Dataset validation:")
    for cls in CLASSES:
        path = Path(dataset_dir) / cls
        if not path.exists():
            raise FileNotFoundError(
                f"Missing folder: {path}\n"
                f"Please create dataset/{cls}/ and add images."
            )
        images = list(path.glob("*.jpg")) + list(path.glob("*.jpeg")) + list(path.glob("*.png"))
        counts[cls] = len(images)
        print(f"   {cls:>8}: {len(images)} images")

    if min(counts.values()) == 0:
        raise ValueError("One or more classes have 0 images!")

    print(f"\n   Total images: {sum(counts.values())}")
    return counts


# ─── Step 2: Train / Val / Test split ─────────────────────────────────────────
def split_dataset(dataset_dir: str, output_dir: str):
    """Split images into train/val/test folders."""
    splits = {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO}

    # Create output directories
    for split in splits:
        for cls in CLASSES:
            Path(output_dir, split, cls).mkdir(parents=True, exist_ok=True)

    print("\n✂️  Splitting dataset...")
    for cls in CLASSES:
        src_dir = Path(dataset_dir) / cls
        images  = list(src_dir.glob("*.jpg")) + list(src_dir.glob("*.jpeg")) + list(src_dir.glob("*.png"))
        random.shuffle(images)

        n       = len(images)
        n_train = int(n * TRAIN_RATIO)
        n_val   = int(n * VAL_RATIO)

        split_map = {
            "train": images[:n_train],
            "val":   images[n_train: n_train + n_val],
            "test":  images[n_train + n_val:],
        }

        for split, files in split_map.items():
            for f in files:
                dest = Path(output_dir) / split / cls / f.name
                shutil.copy2(f, dest)
            print(f"   {cls}/{split}: {len(files)} images")

    print("\n✅ Split complete.")


# ─── Step 3: Build data generators ────────────────────────────────────────────
def build_generators(data_dir: str):
    """
    Returns (train_gen, val_gen, test_gen) using ImageDataGenerator.
    Train set uses augmentation; val/test use only rescaling.
    """
    train_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )

    val_test_aug = ImageDataGenerator(rescale=1.0 / 255)

    common_args = dict(
        target_size=IMG_SIZE,
        batch_size=32,
        class_mode="categorical",
        classes=CLASSES,
        seed=SEED,
    )

    train_gen = train_aug.flow_from_directory(
        Path(data_dir) / "train", shuffle=True, **common_args
    )
    val_gen = val_test_aug.flow_from_directory(
        Path(data_dir) / "val", shuffle=False, **common_args
    )
    test_gen = val_test_aug.flow_from_directory(
        Path(data_dir) / "test", shuffle=False, **common_args
    )

    print(f"\n📦 Class indices: {train_gen.class_indices}")
    return train_gen, val_gen, test_gen


# ─── Step 4: Visualise sample images ──────────────────────────────────────────
def visualise_samples(data_dir: str, n_per_class: int = 4):
    """Show a grid of sample images from each class."""
    fig, axes = plt.subplots(len(CLASSES), n_per_class, figsize=(n_per_class * 3, len(CLASSES) * 3))
    fig.suptitle("Sample images — train set", fontsize=14)

    for row, cls in enumerate(CLASSES):
        folder = Path(data_dir) / "train" / cls
        images = list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg")) + list(folder.glob("*.png"))
        random.shuffle(images)
        for col in range(n_per_class):
            ax = axes[row][col]
            if col < len(images):
                img = Image.open(images[col]).resize(IMG_SIZE)
                ax.imshow(img)
            ax.axis("off")
            if col == 0:
                ax.set_title(cls, fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig("sample_images.png", dpi=120)
    plt.show()
    print("📸 sample_images.png saved.")


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    validate_dataset(DATASET_DIR)
    split_dataset(DATASET_DIR, OUTPUT_DIR)
    train_gen, val_gen, test_gen = build_generators(OUTPUT_DIR)
    visualise_samples(OUTPUT_DIR)

    print("\n🚀 Ready to train! Run: python 2_train_model.py")
