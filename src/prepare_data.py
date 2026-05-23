"""
01_prepare_data.py
──────────────────
Reads the FER2013 dataset, cleans it, augments it, and saves
train/val/test splits as numpy .npy files ready for training.

Run:  python 01_prepare_data.py

Pre-solved errors:
  - FileNotFoundError  → clear message if dataset folder missing
  - Class imbalance    → class weights computed and saved
  - Corrupt images     → caught per-file, skipped with warning
  - Wrong pixel range  → forced to [0,1] float32 always
  - Shape mismatch     → all images resized to 48×48 before stacking
"""

import os
import sys
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── Try importing optional heavy libs with friendly errors ─────────────────────
try:
    import cv2
except ImportError:
    sys.exit("❌  opencv-python not found.  Run:  pip install opencv-python")

try:
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight
except ImportError:
    sys.exit("❌  scikit-learn not found.  Run:  pip install scikit-learn")

try:
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except ImportError:
    sys.exit("❌  tensorflow not found.  Run:  pip install tensorflow")

# ── Config ─────────────────────────────────────────────────────────────────────

# FER2013 extracted folder structure:
#   data/
#     train/
#       angry/  disgust/  fear/  happy/  neutral/  sad/  surprise/
#     test/
#       angry/  ...
DATASET_ROOT = Path("data")          # ← change if your folder is named differently
OUTPUT_DIR   = Path("processed")
IMG_SIZE     = 48                    # FER2013 is already 48×48
EMOTIONS     = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
VAL_SPLIT    = 0.15
RANDOM_SEED  = 42

# ── Helpers ────────────────────────────────────────────────────────────────────

def load_split(split_dir: Path):
    """Load all images from a train/ or test/ folder → X, y arrays."""
    X, y = [], []
    for label_idx, emotion in enumerate(EMOTIONS):
        emotion_dir = split_dir / emotion
        if not emotion_dir.exists():
            # Try title-case folder names too
            emotion_dir = split_dir / emotion.capitalize()
        if not emotion_dir.exists():
            print(f"  ⚠️  Folder not found, skipping: {emotion_dir}")
            continue

        files = list(emotion_dir.glob("*.jpg")) + list(emotion_dir.glob("*.png"))
        print(f"  {emotion:10s} → {len(files):5d} images")

        for fpath in files:
            try:
                img = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise ValueError("cv2.imread returned None")
                # FIX: always resize — some FER images are slightly off
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                # Normalize to [0, 1] float32
                img = img.astype(np.float32) / 255.0
                X.append(img)
                y.append(label_idx)
            except Exception as e:
                print(f"    ⚠️  Skipping corrupt file {fpath.name}: {e}")

    if len(X) == 0:
        sys.exit(f"❌  No images loaded from {split_dir}. Check your folder structure.")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    # Add channel dim: (N, 48, 48) → (N, 48, 48, 1)
    X = X[..., np.newaxis]
    return X, y


def augment_array(X: np.ndarray, y: np.ndarray):
    """
    Light augmentation on the training set using Keras ImageDataGenerator.
    Returns augmented X, y (same size — one aug copy per original image).
    We keep it mild: heavy augmentation causes emotion-label noise.
    """
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,   # faces are symmetric; safe to flip
        zoom_range=0.1,
    )
    X_aug, y_aug = [], []
    # Generate exactly one augmented copy per image
    for xi, yi in zip(X, y):
        xi_batch = xi[np.newaxis]          # shape (1, 48, 48, 1)
        for x_new in datagen.flow(xi_batch, batch_size=1):
            X_aug.append(x_new[0])
            y_aug.append(yi)
            break                          # only one augmented sample per image

    X_aug = np.array(X_aug, dtype=np.float32)
    y_aug = np.array(y_aug, dtype=np.int32)
    # Combine original + augmented
    X_out = np.concatenate([X, X_aug], axis=0)
    y_out = np.concatenate([y, y_aug], axis=0)
    return X_out, y_out


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    # ── 1. Validate dataset folder exists ─────────────────────────────────────
    train_dir = DATASET_ROOT / "train"
    test_dir  = DATASET_ROOT / "test"

    if not DATASET_ROOT.exists():
        sys.exit(
            f"\n❌  Dataset folder '{DATASET_ROOT}' not found.\n"
            f"    Make sure you extracted FER2013 here:\n"
            f"    emotion-from-scratch/\n"
            f"      data/\n"
            f"        train/angry/ train/happy/ ... \n"
            f"        test/angry/  test/happy/  ...\n"
        )

    OUTPUT_DIR.mkdir(exist_ok=True)

    # ── 2. Load raw data ───────────────────────────────────────────────────────
    print("\n📂  Loading training images...")
    X_train_raw, y_train_raw = load_split(train_dir)
    print(f"    Loaded {len(X_train_raw)} training images  shape={X_train_raw.shape}")

    print("\n📂  Loading test images...")
    X_test, y_test = load_split(test_dir)
    print(f"    Loaded {len(X_test)} test images  shape={X_test.shape}")

    # ── 3. Train / validation split ────────────────────────────────────────────
    print(f"\n✂️   Splitting train → train + val  ({int(VAL_SPLIT*100)}% val)...")
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_raw, y_train_raw,
        test_size=VAL_SPLIT,
        random_state=RANDOM_SEED,
        stratify=y_train_raw,   # keep class balance in both halves
    )
    print(f"    Train: {len(X_train)}  Val: {len(X_val)}")

    # ── 4. Augment training set ────────────────────────────────────────────────
    print("\n🔀  Augmenting training set (doubles size)...")
    X_train, y_train = augment_array(X_train, y_train)
    print(f"    After augmentation: {len(X_train)} samples")

    # ── 5. Class weights (handles class imbalance) ─────────────────────────────
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes.tolist(), weights.tolist()))
    print("\n⚖️   Class weights (for imbalanced classes):")
    for idx, w in class_weight_dict.items():
        print(f"    {EMOTIONS[idx]:10s}: {w:.3f}")

    # ── 6. Save ────────────────────────────────────────────────────────────────
    print("\n💾  Saving processed arrays...")
    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy",   X_val)
    np.save(OUTPUT_DIR / "y_val.npy",   y_val)
    np.save(OUTPUT_DIR / "X_test.npy",  X_test)
    np.save(OUTPUT_DIR / "y_test.npy",  y_test)
    np.save(OUTPUT_DIR / "class_weights.npy", np.array(list(class_weight_dict.values())))

    print(f"\n✅  Done!  Saved to ./{OUTPUT_DIR}/")
    print(f"    X_train: {X_train.shape}  y_train: {y_train.shape}")
    print(f"    X_val:   {X_val.shape}  y_val:   {y_val.shape}")
    print(f"    X_test:  {X_test.shape}  y_test:  {y_test.shape}")
    print("\n    Next step → run:  python 02_train_model.py\n")


if __name__ == "__main__":
    main()
