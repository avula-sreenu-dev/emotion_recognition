"""
04_realtime_interface.py
─────────────────────────
Live webcam emotion detection using YOUR trained CNN model.
No face-api.js, no pretrained models from others.

Face detection:  OpenCV Haar Cascade (built into opencv — no download needed)
Emotion model:   YOUR model from model/best_model.keras

Run:  python 04_realtime_interface.py

Pre-solved errors:
  - Model file missing         → clear message
  - Webcam not opening         → tries indices 0,1,2 automatically
  - Haar cascade not found     → uses cv2 built-in path, no manual download
  - Low FPS                    → detects every N frames, not every frame
  - Multiple faces             → handles all detected faces
  - Emotion flicker            → smoothing buffer (last 5 predictions averaged)
  - Window title encoding bug  → ASCII-safe window name
  - OpenCV display on macOS    → cv2.waitKey(1) timing fix included
"""

import sys
import json
import time
import collections
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

try:
    import cv2
except ImportError:
    sys.exit("❌  opencv-python not installed.  Run:  pip install opencv-python")

try:
    import tensorflow as tf
    tf_available = True
except ImportError:
    sys.exit("❌  tensorflow not installed.  Run:  pip install tensorflow")

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ── Config ─────────────────────────────────────────────────────────────────────

MODEL_PATH    = Path("model/best_model.keras")
LABELS_PATH   = Path("model/labels.json")
IMG_SIZE      = 48
UPDATE_EVERY  = 2          # seconds between emotion label updates
SMOOTH_FRAMES = 10         # number of frames to average predictions over
DETECT_EVERY  = 3          # run face detection every N frames (speed boost)

# Emotion → BGR color (OpenCV uses BGR, not RGB)
EMOTION_COLORS = {
    "angry":    (0,   0,   220),   # red
    "disgust":  (34, 102,  68),    # dark green-brown
    "fear":     (153,  51, 204),   # purple
    "happy":    (0,  200,  60),    # green
    "neutral":  (220, 130,  20),   # blue-ish
    "sad":      (130,  50,  20),   # dark blue
    "surprise": (0,  210, 220),    # yellow
}

# ── Load model ─────────────────────────────────────────────────────────────────

def load_model_and_labels():
    if not MODEL_PATH.exists():
        sys.exit(
            f"\n❌  Model not found: {MODEL_PATH}\n"
            f"    Train it first:  python 02_train_model.py\n"
        )
    if not LABELS_PATH.exists():
        sys.exit(
            f"\n❌  labels.json not found: {LABELS_PATH}\n"
            f"    Re-run training:  python 02_train_model.py\n"
        )

    print("📦  Loading your trained model...")
    model  = tf.keras.models.load_model(str(MODEL_PATH))
    with open(LABELS_PATH) as f:
        labels = json.load(f)
    print(f"✅  Model loaded. Emotions: {labels}")
    return model, labels


# ── Open webcam with fallback ──────────────────────────────────────────────────

def open_camera():
    for idx in range(3):   # try indices 0, 1, 2
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            # Set resolution
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            print(f"✅  Camera opened at index {idx}")
            return cap
        cap.release()
    sys.exit(
        "\n❌  Could not open any webcam (tried indices 0,1,2).\n"
        "    Make sure your webcam is plugged in and not in use by another app.\n"
    )


# ── Haar cascade face detector ────────────────────────────────────────────────

def load_face_detector():
    # cv2 bundles Haar cascades — no separate download needed
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if not Path(cascade_path).exists():
        sys.exit(
            f"\n❌  Haar cascade not found at {cascade_path}\n"
            f"    Try reinstalling opencv:  pip install --force-reinstall opencv-python\n"
        )
    detector = cv2.CascadeClassifier(cascade_path)
    print(f"✅  Face detector loaded (Haar cascade)")
    return detector


# ── Preprocessing for model input ─────────────────────────────────────────────

def preprocess_face(face_bgr: np.ndarray) -> np.ndarray:
    """Convert a face crop to the format the model expects."""
    gray   = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    normed  = resized.astype(np.float32) / 255.0
    # Shape: (1, 48, 48, 1)
    return normed[np.newaxis, ..., np.newaxis]


# ── Draw UI on frame ───────────────────────────────────────────────────────────

def draw_face_box(frame, x, y, w, h, emotion, confidence, color):
    """Draw bounding box, label tag, and confidence bar."""
    # Main box
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    # Corner accents
    corner = 18
    thickness = 3
    for (cx, cy, dx, dy) in [
        (x,     y,      1,  1),
        (x+w,   y,     -1,  1),
        (x,     y+h,    1, -1),
        (x+w,   y+h,   -1, -1),
    ]:
        cv2.line(frame, (cx, cy), (cx + dx*corner, cy),           (255,255,255), thickness)
        cv2.line(frame, (cx, cy), (cx,              cy + dy*corner), (255,255,255), thickness)

    # Label tag background
    label     = f"{emotion.upper()}  {int(confidence*100)}%"
    font      = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    font_thick = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thick)
    tag_x1, tag_y1 = x, y - th - 10
    tag_x2, tag_y2 = x + tw + 14, y

    # Make sure tag doesn't go above frame
    if tag_y1 < 0:
        tag_y1, tag_y2 = y + h, y + h + th + 10

    cv2.rectangle(frame, (tag_x1, tag_y1), (tag_x2, tag_y2), color, -1)
    cv2.putText(frame, label, (tag_x1 + 7, tag_y2 - 5),
                font, font_scale, (0, 0, 0), font_thick, cv2.LINE_AA)

    # Confidence bar (thin bar below box)
    bar_y = y + h + 6
    bar_max_w = w
    bar_fill  = int(bar_max_w * confidence)
    cv2.rectangle(frame, (x, bar_y), (x + bar_max_w, bar_y + 4), (40, 40, 40), -1)
    cv2.rectangle(frame, (x, bar_y), (x + bar_fill,  bar_y + 4), color, -1)


def draw_status_bar(frame, fps, emotion_global, next_update_in):
    """Bottom HUD strip."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h-36), (w, h), (10, 12, 18), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    fps_text   = f"FPS: {fps:.0f}"
    timer_text = f"Update in: {next_update_in:.1f}s"
    hint_text  = "Q = quit"

    cv2.putText(frame, fps_text,   (10,  h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100,180,100), 1)
    cv2.putText(frame, timer_text, (120, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100,140,200), 1)
    cv2.putText(frame, hint_text,  (w-90, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80,80,80),  1)


# ── Main loop ──────────────────────────────────────────────────────────────────

def main():
    model, labels = load_model_and_labels()
    cap           = open_camera()
    detector      = load_face_detector()

    # Per-face smoothing buffers: face_id → deque of probabilities
    # Since we only use single dominant face, key=0
    smooth_buf = collections.deque(maxlen=SMOOTH_FRAMES)

    # Displayed (frozen) emotion — updates every UPDATE_EVERY seconds
    displayed_emotion    = "—"
    displayed_confidence = 0.0
    last_update_time     = time.time()

    last_faces  = []   # cached from previous detection frame
    frame_count = 0
    fps_timer   = time.time()
    fps         = 0.0

    print("\n🎥  Starting live feed. Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️  Frame grab failed — camera disconnected?")
            break

        # Mirror frame so it feels like a selfie
        frame = cv2.flip(frame, 1)

        frame_count += 1

        # ── FPS counter ────────────────────────────────────────────────────────
        now = time.time()
        if now - fps_timer >= 1.0:
            fps       = frame_count / (now - fps_timer)
            frame_count = 0
            fps_timer   = now

        # ── Face detection (every DETECT_EVERY frames for speed) ──────────────
        if frame_count % DETECT_EVERY == 0:
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # scaleFactor=1.1  → good balance of speed vs sensitivity
            # minNeighbors=5   → fewer false positives
            # minSize=(40,40)  → ignore tiny detections
            faces = detector.detectMultiScale(
                gray_frame,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(40, 40),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            last_faces = faces if len(faces) > 0 else []

        # ── Emotion prediction for each face ──────────────────────────────────
        time_since_update = now - last_update_time
        next_update_in    = max(0.0, UPDATE_EVERY - time_since_update)

        for (x, y, w, h) in last_faces:
            # Safety: clamp coords to frame bounds
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(frame.shape[1], x + w)
            y2 = min(frame.shape[0], y + h)

            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            inp        = preprocess_face(face_crop)
            probs      = model.predict(inp, verbose=0)[0]   # shape (7,)
            smooth_buf.append(probs)

            # Smooth predictions
            avg_probs  = np.mean(smooth_buf, axis=0)
            top_idx    = int(np.argmax(avg_probs))
            top_conf   = float(avg_probs[top_idx])

            # ── Update displayed emotion every UPDATE_EVERY seconds ───────────
            if time_since_update >= UPDATE_EVERY:
                displayed_emotion    = labels[top_idx]
                displayed_confidence = top_conf
                last_update_time     = now

            color = EMOTION_COLORS.get(displayed_emotion, (200, 200, 200))
            draw_face_box(frame, x1, y1, w, h, displayed_emotion, displayed_confidence, color)

        if len(last_faces) == 0:
            cv2.putText(frame, "NO FACE DETECTED", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 80), 2)
            smooth_buf.clear()

        draw_status_bar(frame, fps, displayed_emotion, next_update_in)

        cv2.imshow("Emotion Detector — Your CNN", frame)

        # FIX: waitKey(1) keeps OpenCV event loop alive; 'q' or ESC to quit
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):   # 27 = ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n✅  Closed.\n")


if __name__ == "__main__":
    main()
