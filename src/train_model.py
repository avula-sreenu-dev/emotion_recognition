"""
02_train_model.py
─────────────────
Builds a CNN from scratch and trains it on the processed FER2013 data.

Architecture:  Mini-VGGNet style CNN (no pretrained weights anywhere)
  Block 1: Conv→BN→ReLU → Conv→BN→ReLU → MaxPool → Dropout
  Block 2: Conv→BN→ReLU → Conv→BN→ReLU → MaxPool → Dropout
  Block 3: Conv→BN→ReLU → Conv→BN→ReLU → MaxPool → Dropout
  Head:    Flatten → Dense(256) → BN → ReLU → Dropout → Dense(7, softmax)

Run:  python 02_train_model.py

Pre-solved errors:
  - OOM (out-of-memory GPU/CPU)   → batch_size kept at 64; reduce to 32 if crash
  - Exploding/vanishing gradients → BatchNorm after every conv layer
  - Overfitting                   → Dropout + data augmentation + early stopping
  - Missing processed files       → clear error message pointing to step 1
  - Training divergence           → LR scheduler + ReduceLROnPlateau callback
  - Model save failure            → saves to .keras format (TF2 recommended)
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── GPU memory growth fix (prevents TF from grabbing all VRAM) ────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress TF noise
try:
    import tensorflow as tf
    gpus = tf.config.experimental.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if gpus:
        print(f"🖥️   GPU found: {len(gpus)} device(s)")
    else:
        print("🖥️   No GPU found — training on CPU (will be slower, ~30–60 min)")
except ImportError:
    sys.exit("❌  tensorflow not installed.  Run:  pip install tensorflow")

from tensorflow.keras import layers, models, callbacks, optimizers, regularizers

# ── Config ─────────────────────────────────────────────────────────────────────

PROCESSED_DIR = Path("processed")
OUTPUT_DIR    = Path("model")
EMOTIONS      = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NUM_CLASSES   = len(EMOTIONS)
IMG_SIZE      = 48
BATCH_SIZE    = 64      # ⚠️  If you get OOM errors, change this to 32 or 16
EPOCHS        = 80      # Early stopping will cut this short if needed
LEARNING_RATE = 1e-3
RANDOM_SEED   = 42

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── Load data ──────────────────────────────────────────────────────────────────

def load_data():
    required = ["X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy",
                "X_test.npy", "y_test.npy", "class_weights.npy"]
    missing = [f for f in required if not (PROCESSED_DIR / f).exists()]
    if missing:
        sys.exit(
            f"\n❌  Missing processed files: {missing}\n"
            f"    Run step 1 first:  python 01_prepare_data.py\n"
        )

    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    X_val   = np.load(PROCESSED_DIR / "X_val.npy")
    y_val   = np.load(PROCESSED_DIR / "y_val.npy")
    X_test  = np.load(PROCESSED_DIR / "X_test.npy")
    y_test  = np.load(PROCESSED_DIR / "y_test.npy")
    cw_arr  = np.load(PROCESSED_DIR / "class_weights.npy")
    class_weights = {i: float(cw_arr[i]) for i in range(len(cw_arr))}

    print(f"✅  Data loaded.")
    print(f"    Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test, class_weights


# ── Model architecture ─────────────────────────────────────────────────────────

def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 1), num_classes=NUM_CLASSES):
    """
    Mini-VGGNet CNN built entirely from scratch.
    No transfer learning, no pretrained weights.

    Design choices:
    - BatchNorm after every Conv → stabilizes training, reduces need for high LR
    - L2 regularization on conv kernels → prevents overfitting
    - Progressive Dropout: 0.25 after pool, 0.5 in head
    - Global Average Pooling option commented out — Dense is better for small imgs
    """
    reg = regularizers.l2(1e-4)

    inp = layers.Input(shape=input_shape)

    # ── Block 1: 32 filters ────────────────────────────────────────────────────
    x = layers.Conv2D(32, (3,3), padding="same", kernel_regularizer=reg)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(32, (3,3), padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D(pool_size=(2,2))(x)    # 48→24
    x = layers.Dropout(0.25)(x)

    # ── Block 2: 64 filters ────────────────────────────────────────────────────
    x = layers.Conv2D(64, (3,3), padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(64, (3,3), padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D(pool_size=(2,2))(x)    # 24→12
    x = layers.Dropout(0.25)(x)

    # ── Block 3: 128 filters ───────────────────────────────────────────────────
    x = layers.Conv2D(128, (3,3), padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(128, (3,3), padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D(pool_size=(2,2))(x)    # 12→6
    x = layers.Dropout(0.25)(x)

    # ── Classification head ────────────────────────────────────────────────────
    x = layers.Flatten()(x)
    x = layers.Dense(256, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)

    out = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inp, outputs=out)
    return model


# ── Training ───────────────────────────────────────────────────────────────────

def train():
    X_train, y_train, X_val, y_val, X_test, y_test, class_weights = load_data()

    OUTPUT_DIR.mkdir(exist_ok=True)

    # ── Build & compile ────────────────────────────────────────────────────────
    model = build_model()
    model.summary()

    # Adam with initial LR; scheduler will reduce it during training
    opt = optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=opt,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # ── Callbacks ──────────────────────────────────────────────────────────────
    cb_list = [
        # Stop if val_loss doesn't improve for 12 epochs
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
            verbose=1,
        ),
        # Halve LR if val_loss plateaus for 6 epochs
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=6,
            min_lr=1e-6,
            verbose=1,
        ),
        # Save best model checkpoint
        callbacks.ModelCheckpoint(
            filepath=str(OUTPUT_DIR / "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        # CSV log of every epoch
        callbacks.CSVLogger(str(OUTPUT_DIR / "training_log.csv")),
    ]

    # ── Fit ────────────────────────────────────────────────────────────────────
    print(f"\n🚀  Training for up to {EPOCHS} epochs (early stopping enabled)...")
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        class_weight=class_weights,   # handle class imbalance
        callbacks=cb_list,
        verbose=1,
    )

    # ── Evaluate on test set ───────────────────────────────────────────────────
    print("\n📊  Evaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"    Test accuracy: {test_acc*100:.2f}%")
    print(f"    Test loss:     {test_loss:.4f}")

    # ── Per-class accuracy (important: overall acc hides weak emotions) ────────
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\n📋  Per-class accuracy:")
    for i, emotion in enumerate(EMOTIONS):
        mask     = (y_test == i)
        if mask.sum() == 0:
            continue
        cls_acc  = (y_pred[mask] == i).mean() * 100
        print(f"    {emotion:10s}: {cls_acc:.1f}%  ({mask.sum()} samples)")

    # ── Save history for plotting ──────────────────────────────────────────────
    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(OUTPUT_DIR / "history.json", "w") as f:
        json.dump(hist_dict, f, indent=2)

    # ── Save final model (in case best checkpoint missed something) ────────────
    model.save(OUTPUT_DIR / "final_model.keras")

    # ── Save emotion label map for inference ──────────────────────────────────
    with open(OUTPUT_DIR / "labels.json", "w") as f:
        json.dump(EMOTIONS, f)

    print(f"\n✅  Training complete!")
    print(f"    Best model → {OUTPUT_DIR}/best_model.keras")
    print(f"    Training log → {OUTPUT_DIR}/training_log.csv")
    print(f"\n    Next step → run:  python 03_evaluate_plot.py\n")


if __name__ == "__main__":
    train()
