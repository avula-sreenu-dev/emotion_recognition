"""
03_evaluate_plot.py
───────────────────
Loads the trained model, produces:
  - Confusion matrix (saved as PNG)
  - Training accuracy / loss curves (saved as PNG)
  - Full classification report (precision, recall, F1 per emotion)

Run:  python 03_evaluate_plot.py

Pre-solved errors:
  - Model file not found  → friendly message pointing to step 2
  - matplotlib backend issues on headless servers  → Agg backend forced
"""

import sys
import json
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")   # FIX: headless-safe backend (no display required)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

try:
    import tensorflow as tf
except ImportError:
    sys.exit("❌  tensorflow not installed.")

try:
    from sklearn.metrics import (
        confusion_matrix, classification_report, ConfusionMatrixDisplay
    )
except ImportError:
    sys.exit("❌  scikit-learn not installed.")

# ── Config ─────────────────────────────────────────────────────────────────────

PROCESSED_DIR = Path("processed")
MODEL_DIR     = Path("model")
OUTPUT_DIR    = Path("plots")
EMOTIONS      = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# ── Load model ─────────────────────────────────────────────────────────────────

def load_model():
    model_path = MODEL_DIR / "best_model.keras"
    if not model_path.exists():
        sys.exit(
            f"\n❌  Model not found at {model_path}\n"
            f"    Run training first:  python 02_train_model.py\n"
        )
    print(f"📦  Loading model from {model_path}...")
    return tf.keras.models.load_model(str(model_path))


# ── Plot helpers ───────────────────────────────────────────────────────────────

def plot_training_curves(history: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0e1117")

    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e")
        ax.xaxis.label.set_color("#8b949e")
        ax.yaxis.label.set_color("#8b949e")
        ax.title.set_color("#e6edf3")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    # Accuracy
    axes[0].plot(history["accuracy"],     color="#238636", linewidth=2, label="train")
    axes[0].plot(history["val_accuracy"], color="#1f6feb", linewidth=2, label="val",
                 linestyle="--")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")
    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    # Loss
    axes[1].plot(history["loss"],     color="#da3633", linewidth=2, label="train")
    axes[1].plot(history["val_loss"], color="#f0883e", linewidth=2, label="val",
                 linestyle="--")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")

    plt.tight_layout()
    out_path = out_dir / "training_curves.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📈  Training curves → {out_path}")


def plot_confusion_matrix(y_true, y_pred, out_dir: Path):
    cm  = confusion_matrix(y_true, y_pred)
    # Normalize to percentages per true class
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=EMOTIONS)
    disp.plot(
        ax=ax,
        cmap="Blues",
        colorbar=True,
        values_format=".0%",
    )
    ax.set_title("Confusion Matrix (% of true class)", color="#e6edf3", pad=12)
    ax.tick_params(colors="#8b949e")
    ax.xaxis.label.set_color("#8b949e")
    ax.yaxis.label.set_color("#8b949e")
    plt.xticks(rotation=30, ha="right")

    out_path = out_dir / "confusion_matrix.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0e1117")
    plt.close()
    print(f"  🔲  Confusion matrix → {out_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    model = load_model()

    # Load test data
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")

    print("🔍  Running predictions on test set...")
    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    # ── Classification report ──────────────────────────────────────────────────
    print("\n📋  Classification Report:\n")
    report = classification_report(y_test, y_pred, target_names=EMOTIONS, digits=3)
    print(report)

    # Save report to file
    with open(OUTPUT_DIR / "classification_report.txt", "w") as f:
        f.write(report)

    # ── Load training history ──────────────────────────────────────────────────
    history_path = MODEL_DIR / "history.json"
    if history_path.exists():
        with open(history_path) as f:
            history = json.load(f)
        plot_training_curves(history, OUTPUT_DIR)
    else:
        print("  ⚠️  history.json not found — skipping training curves")

    # ── Confusion matrix ───────────────────────────────────────────────────────
    plot_confusion_matrix(y_test, y_pred, OUTPUT_DIR)

    # ── Overall stats ──────────────────────────────────────────────────────────
    overall_acc = (y_pred == y_test).mean() * 100
    print(f"\n✅  Overall test accuracy: {overall_acc:.2f}%")
    print(f"    Plots saved to ./{OUTPUT_DIR}/")
    print(f"\n    Next step → run:  python 04_realtime_interface.py\n")


if __name__ == "__main__":
    main()
