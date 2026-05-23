# 🎭 Emotion Detector — Built From Scratch

Your own CNN, your own training, your own model. Zero borrowed pretrained weights.

---

## Part 1 — How the previous version was built (10-line brief)

1. Loaded face-api.js from a CDN — a JavaScript library with pretrained model weights baked in
2. On page load, the browser downloaded ~6 MB of weights someone else trained
3. `detectSingleFace()` ran TinyFaceDetector — a MobileNet variant, not ours
4. `withFaceExpressions()` ran FaceExpressionNet — again, not ours
5. The canvas overlay was CSS-flipped along with the video → text appeared mirrored
6. We fixed it by flipping only the `<video>` tag and mirroring X coords in JS manually
7. Detection updated every frame via `requestAnimationFrame` → thrashed the CPU
8. Emotion display froze every 2 seconds via a timestamp delta check
9. Bounding box color was swapped based on the dominant emotion string
10. The whole thing ran in the browser with no Python, no training — just someone else's model

**This version**: you train a CNN yourself, from raw pixel data, and run it with Python + OpenCV.

---

## Part 2 — Dataset

### Which dataset to use: FER2013

**URL**: https://www.kaggle.com/datasets/msambare/fer2013

**Why FER2013 specifically:**
- 35,887 grayscale images, 48×48 pixels each
- 7 emotion classes: angry, disgust, fear, happy, neutral, sad, surprise
- Pre-split into `train/` and `test/` folders
- Industry standard benchmark — you can compare your results to published papers
- Free to download (requires a Kaggle account)
- Compact enough to train on a laptop CPU (overnight) or GPU (1–2 hours)

**Known limitation** (be aware): FER2013 has ~10–15% mislabelled images. This is normal
and expected. Your model will hit ~60–68% test accuracy — that's not a bug, that's the
dataset ceiling. Published papers max out around 72–75%.

---

## Part 3 — Accounts and software to install

### 3.1 — Kaggle account (to download the dataset)

1. Go to https://www.kaggle.com
2. Click **Register** → sign up with Google or email
3. Verify your email
4. Go to your profile → **Settings** → scroll to **API** section
5. Click **Create New Token** → downloads `kaggle.json`
6. Move `kaggle.json` to:
   - **Mac/Linux**: `~/.kaggle/kaggle.json`
   - **Windows**: `C:\Users\YourName\.kaggle\kaggle.json`
7. Set permissions (Mac/Linux only): `chmod 600 ~/.kaggle/kaggle.json`

### 3.2 — Python

You need Python 3.9, 3.10, or 3.11. (TF doesn't support 3.12 fully yet.)

Check your version:
```bash
python --version
```

If not installed: https://www.python.org/downloads/

**Windows users**: during installation, check ✅ "Add Python to PATH"

### 3.3 — Git

Check if installed:
```bash
git --version
```

If not: https://git-scm.com/downloads

### 3.4 — VS Code (recommended editor)

https://code.visualstudio.com  
Install the Python extension by Microsoft inside VS Code.

### 3.5 — (Optional but recommended) NVIDIA GPU

If your laptop has an NVIDIA GPU, training will be 10–20× faster.
You need CUDA Toolkit 11.8:
- https://developer.nvidia.com/cuda-11-8-0-download-archive

Then install TensorFlow-GPU: the regular `pip install tensorflow` auto-detects CUDA on TF 2.13+.

If no GPU — CPU training is fine. Expect 30–60 minutes for 80 epochs.

---

## Part 4 — Project folder structure

```
emotion-from-scratch/
├── src/
│   ├── 01_prepare_data.py       ← clean + augment + split dataset
│   ├── 02_train_model.py        ← build CNN architecture + train
│   ├── 03_evaluate_plot.py      ← confusion matrix + accuracy curves
│   └── 04_realtime_interface.py ← live webcam with your model
├── data/                        ← you create this; put FER2013 here
│   ├── train/
│   │   ├── angry/
│   │   ├── disgust/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── neutral/
│   │   ├── sad/
│   │   └── surprise/
│   └── test/
│       └── (same structure)
├── processed/                   ← auto-created by 01_prepare_data.py
├── model/                       ← auto-created by 02_train_model.py
├── plots/                       ← auto-created by 03_evaluate_plot.py
├── requirements.txt
└── README.md
```

---

## Part 5 — Step-by-step setup

### Step 1: Download the dataset

```bash
pip install kaggle
kaggle datasets download -d msambare/fer2013
unzip fer2013.zip -d data
```

The unzipped structure should have `data/train/` and `data/test/` with emotion subfolders.

> ⚠️ WARNING: Some Kaggle FER2013 downloads come as a single `fer2013.csv` instead of
> image folders. If that happens, run this one-time conversion:
>
> ```bash
> python convert_csv_to_images.py
> ```
>
> (See the convert script below — it's included.)

### Step 2: Create virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python -m venv venv
source venv/bin/activate
```

You'll see `(venv)` in your prompt. Always activate this before running any script.

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

This installs: TensorFlow, OpenCV, scikit-learn, NumPy, Matplotlib.

> ⚠️ WARNING: On some systems, `pip install tensorflow` installs TF but it fails to
> find your GPU. To check:
> ```python
> python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
> ```
> If it shows `[]` and you have an NVIDIA GPU, run:
> ```bash
> pip install tensorflow[and-cuda]
> ```

### Step 4: Prepare data

```bash
cd src
python 01_prepare_data.py
```

What it does:
- Loads all images from `data/train/` and `data/test/`
- Resizes to 48×48, converts to float32 [0,1]
- Splits train into train+val (85%/15%)
- Applies light augmentation (doubles training data)
- Computes class weights for imbalanced classes (disgust has very few images)
- Saves `.npy` files to `processed/`

Expected output: ~25,000 training samples after augmentation.

### Step 5: Train the model

```bash
python 02_train_model.py
```

What it does:
- Builds a 3-block CNN from scratch (no pretrained weights)
- Trains with early stopping, learning rate reduction
- Saves best checkpoint to `model/best_model.keras`
- Prints per-class accuracy at the end

**Expected training time:**
- GPU (NVIDIA): 20–40 minutes
- CPU (modern laptop): 45–90 minutes

**Expected accuracy:**
- Val accuracy: 60–65%
- Test accuracy: 58–67%

This is normal for FER2013. The dataset itself has ~15% label noise.

> ⚠️ WARNING: If you get `OOM` (out of memory) crash, open `02_train_model.py`
> and change: `BATCH_SIZE = 64` → `BATCH_SIZE = 32`

### Step 6: Evaluate

```bash
python 03_evaluate_plot.py
```

Saves to `plots/`:
- `training_curves.png` — accuracy and loss over epochs
- `confusion_matrix.png` — which emotions get confused for which
- `classification_report.txt` — precision, recall, F1 per emotion

Look at the confusion matrix. Common confusions in FER2013:
- Fear ↔ Surprise (visually very similar)
- Disgust ↔ Angry (both involve frowning)

### Step 7: Run live webcam

```bash
python 04_realtime_interface.py
```

Your trained CNN runs on your webcam feed.  
Face detection uses OpenCV's Haar Cascade (bundled with OpenCV, no download).  
Press **Q** or **ESC** to quit.

---

## Part 6 — Common errors and fixes

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: cv2` | OpenCV not installed | `pip install opencv-python` |
| `OOM` during training | Batch too large for RAM | Set `BATCH_SIZE = 32` or `16` in `02_train_model.py` |
| `No images loaded` | Wrong folder structure | Check `data/train/happy/*.jpg` exists |
| `Camera not found` | Webcam not connected | Plug in webcam; script tries indices 0,1,2 |
| `Model not found` | Skipped training step | Run step 5 first |
| `CUDA_ERROR_OUT_OF_MEMORY` | GPU VRAM full | Reduce `BATCH_SIZE` |
| `Permission denied: kaggle.json` | Wrong file permissions | `chmod 600 ~/.kaggle/kaggle.json` |
| Training accuracy stuck at 14% | Learning rate too high | Already handled — `ReduceLROnPlateau` auto-fixes this |
| `UserWarning: Your input ran out` | Augmentation batch mismatch | Already patched in our augment function |

---

## Part 7 — CSV to image folder converter

If your FER2013 download is a CSV file instead of image folders, create this file
as `convert_csv_to_images.py` in your project root and run it once:

```python
import os
import csv
import numpy as np
from PIL import Image
from pathlib import Path

CSV_PATH = "data/fer2013.csv"
OUT_DIR  = Path("data")
EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

with open(CSV_PATH) as f:
    reader = csv.DictReader(f)
    for row in reader:
        emotion  = EMOTIONS[int(row["emotion"])]
        split    = "train" if row["Usage"] == "Training" else "test"
        out_dir  = OUT_DIR / split / emotion
        out_dir.mkdir(parents=True, exist_ok=True)

        pixels   = np.array(row["pixels"].split(), dtype=np.uint8).reshape(48, 48)
        img      = Image.fromarray(pixels, mode="L")
        count    = len(list(out_dir.glob("*.png")))
        img.save(out_dir / f"{count:05d}.png")

print("Done converting CSV to image folders.")
```

---

## Part 8 — Push to GitHub

```bash
# 1. Initialise (from the project root)
git init
git add .
git commit -m "emotion detector from scratch — CNN trained on FER2013"

# 2. Create repo on github.com (don't add README there — you already have one)
# Then:
git remote add origin https://github.com/YOUR_USERNAME/emotion-from-scratch.git
git branch -M main
git push -u origin main

# 3. Future pushes (after any change)
git add .
git commit -m "describe your change"
git push
```

> ⚠️ The `processed/` and `model/` folders are large binary files.
> Add them to `.gitignore` so they don't go to GitHub:
>
> ```
> processed/
> model/
> data/
> venv/
> __pycache__/
> *.pyc
> plots/
> ```
> (Already included in your `.gitignore`)

---

## Part 9 — What the CNN architecture looks like

```
Input: (48, 48, 1) grayscale image

Block 1: Conv2D(32) → BN → ReLU → Conv2D(32) → BN → ReLU → MaxPool → Dropout(0.25)
Block 2: Conv2D(64) → BN → ReLU → Conv2D(64) → BN → ReLU → MaxPool → Dropout(0.25)
Block 3: Conv2D(128) → BN → ReLU → Conv2D(128) → BN → ReLU → MaxPool → Dropout(0.25)
Head:    Flatten → Dense(256) → BN → ReLU → Dropout(0.5) → Dense(7, softmax)

Total parameters: ~1.2 million
```

Why this design:
- BatchNorm stabilises training (no vanishing gradients)
- L2 regularisation reduces overfitting
- Progressive Dropout (25% after conv, 50% in head) prevents memorisation
- Softmax output gives you a probability per emotion (used for confidence bars)
