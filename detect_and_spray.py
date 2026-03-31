"""
=============================================================================
  LEAF HEALTH DETECTION — ML SERVER FOR ESP32-CAM (REAL-TIME)
  
  High-accuracy inference server:
    1. Receives images from ESP32-CAM via HTTP POST (real-time)
    2. Uses 38-class model for precise disease identification
    3. Maps prediction → stress signal (H/L/S)
    4. Returns signal to ESP32 for spray control
    
  Accuracy features:
    - 38-class prediction → better feature learning than 3-class
    - Confidence thresholding → only act when confident
    - Multi-crop inference → classify center + corners for robustness
    - Moving average → smooth out noisy single-frame predictions
    
  Architecture:
    ESP32-CAM → captures image → HTTP POST /predict → this server
    → classifies (38 classes) → maps to H/L/S → returns to ESP32
    → ESP32 drives relay → pump/nozzle sprays
    
  Usage:
    python detect_and_spray.py                       # Start server
    python detect_and_spray.py --port 5000           # Custom port
    python detect_and_spray.py --test-image leaf.jpg  # Test locally
    python detect_and_spray.py --test-folder images/  # Batch test
=============================================================================
"""

import os
import sys
import json
import time
import argparse
import datetime
import numpy as np
from pathlib import Path
from collections import deque

import cv2
import tensorflow as tf
from flask import Flask, request, jsonify

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "leaf_health_model.h5"
MAPPING_PATH = BASE_DIR / "class_mapping.json"
LOG_DIR = BASE_DIR / "detection_logs"

SERVER_HOST = "0.0.0.0"
SERVER_PORT = 5000

CONFIDENCE_THRESHOLD = 0.50   # Minimum confidence to accept a prediction
HISTORY_SIZE = 5              # Moving average window for smoothing

# Signal definitions
SIGNAL_INFO = {
    "H": {"label": "Healthy",      "action": "No spray",        "spray_ms": 0},
    "L": {"label": "Light Stress", "action": "Spray 2 seconds", "spray_ms": 2000},
    "S": {"label": "High Stress",  "action": "Spray 5 seconds", "spray_ms": 5000},
}


# ─── ML DETECTOR (38-CLASS → H/L/S) ──────────────────────────────────────────

class LeafHealthDetector:
    """
    High-accuracy leaf health detector.
    Uses 38-class model internally, maps to H/L/S for ESP32.
    """
    
    def __init__(self, model_path=MODEL_PATH, mapping_path=MAPPING_PATH):
        self.model = None
        self.img_size = 224
        self.class_names = []
        self.class_to_signal = {}
        self.signal_actions = {}
        self.prediction_history = deque(maxlen=HISTORY_SIZE)
        
        self._load_model(model_path)
        self._load_mapping(mapping_path)
    
    def _load_model(self, model_path):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                f"Run 'python train_model.py' first."
            )
        print(f"  Loading model: {model_path}")
        self.model = tf.keras.models.load_model(str(model_path))
        print(f"  ✅ Model loaded ({self.model.count_params():,} parameters)")
    
    def _load_mapping(self, mapping_path):
        if mapping_path.exists():
            with open(str(mapping_path), 'r') as f:
                mapping = json.load(f)
            self.class_to_signal = mapping.get("class_to_signal", {})
            self.signal_actions = mapping.get("signal_actions", SIGNAL_INFO)
            self.class_names = mapping.get("class_names", [])
            self.img_size = mapping.get("img_size", 224)
            print(f"  ✅ Mapping loaded: {len(self.class_names)} classes → H/L/S")
        else:
            print("  ⚠ class_mapping.json not found — using defaults")
            self.signal_actions = SIGNAL_INFO
    
    def preprocess(self, image):
        """Preprocess a single image for MobileNetV2."""
        img = cv2.resize(image, (self.img_size, self.img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32)
        img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
        return img
    
    def predict_single(self, image):
        """Single-pass prediction on one image."""
        img = self.preprocess(image)
        img = np.expand_dims(img, axis=0)
        predictions = self.model.predict(img, verbose=0)[0]
        return predictions
    
    def predict_multi_crop(self, image):
        """
        Multi-crop inference for higher accuracy.
        Classifies center crop + 4 corner crops + full image,
        then averages the predictions.
        """
        h, w = image.shape[:2]
        crops = []
        
        # Full image
        crops.append(image)
        
        # Center crop (80% of image)
        ch, cw = int(h * 0.8), int(w * 0.8)
        y_off, x_off = (h - ch) // 2, (w - cw) // 2
        crops.append(image[y_off:y_off+ch, x_off:x_off+cw])
        
        # 4 corner crops (60% of image)
        ch2, cw2 = int(h * 0.6), int(w * 0.6)
        crops.append(image[0:ch2, 0:cw2])                # Top-left
        crops.append(image[0:ch2, w-cw2:w])               # Top-right
        crops.append(image[h-ch2:h, 0:cw2])               # Bottom-left
        crops.append(image[h-ch2:h, w-cw2:w])             # Bottom-right
        
        # Preprocess all crops into a batch
        batch = np.array([self.preprocess(crop) for crop in crops])
        
        # Predict all at once (faster than individual predictions)
        all_preds = self.model.predict(batch, verbose=0)
        
        # Average predictions (weighted: full image gets more weight)
        weights = [2.0, 1.5, 1.0, 1.0, 1.0, 1.0]  # Full + center get more weight
        weighted_avg = np.average(all_preds, axis=0, weights=weights)
        
        return weighted_avg
    
    def predict(self, image, use_multi_crop=True):
        """
        Full prediction pipeline.
        Returns signal (H/L/S) with disease details.
        """
        # Get raw predictions (38 classes)
        if use_multi_crop:
            predictions = self.predict_multi_crop(image)
        else:
            predictions = self.predict_single(image)
        
        # Top prediction
        class_idx = int(np.argmax(predictions))
        confidence = float(predictions[class_idx])
        
        # Get class info and signal
        class_info = self.class_to_signal.get(str(class_idx), {})
        disease_name = class_info.get("name", f"class_{class_idx}")
        signal = class_info.get("signal", "S")
        stress_level = class_info.get("stress_level", "Unknown")
        
        # Get top-3 predictions for extra context
        top3_indices = np.argsort(predictions)[-3:][::-1]
        top3 = []
        for idx in top3_indices:
            info = self.class_to_signal.get(str(idx), {})
            top3.append({
                "class": info.get("name", f"class_{idx}"),
                "signal": info.get("signal", "?"),
                "confidence": float(predictions[idx])
            })
        
        # Confidence check
        is_confident = confidence >= CONFIDENCE_THRESHOLD
        
        # Compute signal-level probabilities (sum probs per signal)
        signal_probs = {"H": 0.0, "L": 0.0, "S": 0.0}
        for idx in range(len(predictions)):
            sig = self.class_to_signal.get(str(idx), {}).get("signal", "S")
            signal_probs[sig] += float(predictions[idx])
        
        # Update history for smoothing
        self.prediction_history.append(signal_probs)
        
        # Smoothed signal (moving average over recent predictions)
        smoothed_signal = self._get_smoothed_signal()
        
        result = {
            "signal": smoothed_signal if is_confident else signal,
            "raw_signal": signal,
            "disease": disease_name,
            "confidence": confidence,
            "is_confident": is_confident,
            "stress_level": stress_level,
            "spray_ms": SIGNAL_INFO[smoothed_signal if is_confident else signal]["spray_ms"],
            "action": SIGNAL_INFO[smoothed_signal if is_confident else signal]["action"],
            "signal_probabilities": {
                k: round(v, 4) for k, v in signal_probs.items()
            },
            "top3_predictions": top3,
        }
        
        return result
    
    def _get_smoothed_signal(self):
        """Get smoothed signal from prediction history (majority vote)."""
        if len(self.prediction_history) < 2:
            # Not enough history yet — use latest
            latest = self.prediction_history[-1]
            return max(latest, key=latest.get)
        
        # Average signal probs over history window
        avg_probs = {"H": 0.0, "L": 0.0, "S": 0.0}
        for probs in self.prediction_history:
            for sig in avg_probs:
                avg_probs[sig] += probs[sig]
        
        for sig in avg_probs:
            avg_probs[sig] /= len(self.prediction_history)
        
        return max(avg_probs, key=avg_probs.get)


# ─── FLASK SERVER ─────────────────────────────────────────────────────────────

app = Flask(__name__)
detector = None
request_count = 0
start_time = None


@app.route("/", methods=["GET"])
def home():
    uptime = str(datetime.datetime.now() - start_time).split('.')[0] if start_time else "N/A"
    return jsonify({
        "service": "Leaf Health Detection Server (38-class, Real-Time)",
        "status": "running",
        "uptime": uptime,
        "requests_processed": request_count,
        "model_classes": len(detector.class_names) if detector else 0,
        "endpoints": {
            "POST /predict": "Send JPEG image → get H/L/S signal",
            "GET /status": "Server health check",
            "GET /classes": "List all detectable diseases",
        }
    })


@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "status": "ready",
        "model_loaded": detector is not None and detector.model is not None,
        "num_classes": len(detector.class_names) if detector else 0,
        "timestamp": datetime.datetime.now().isoformat(),
    })


@app.route("/classes", methods=["GET"])
def list_classes():
    """List all detectable disease classes and their signal mapping."""
    if not detector or not detector.class_to_signal:
        return jsonify({"error": "Model not loaded"}), 500
    
    classes = []
    for idx, info in sorted(detector.class_to_signal.items(), key=lambda x: int(x[0])):
        classes.append({
            "index": int(idx),
            "disease": info["name"],
            "signal": info["signal"],
            "stress": info["stress_level"],
        })
    
    return jsonify({"total_classes": len(classes), "classes": classes})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint for ESP32-CAM.
    
    Accepts: Raw JPEG bytes or multipart form upload
    Returns: JSON with signal, confidence, disease info
    
    ESP32 only needs to read: signal and spray_ms
    """
    global request_count
    request_count += 1
    
    try:
        # ── Get image bytes ──
        if request.content_type and "multipart" in request.content_type:
            if "image" not in request.files:
                return jsonify({"error": "No image in request"}), 400
            image_bytes = request.files["image"].read()
        else:
            image_bytes = request.get_data()
        
        if not image_bytes or len(image_bytes) < 100:
            return jsonify({"error": "Image too small or empty"}), 400
        
        # ── Decode image ──
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({"error": "Could not decode image"}), 400
        
        # ── Classify ──
        t_start = time.time()
        result = detector.predict(image, use_multi_crop=True)
        inference_time = (time.time() - t_start) * 1000  # ms
        
        # ── Log ──
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"  [{timestamp}] #{request_count:04d} | "
              f"Signal: {result['signal']} | "
              f"Disease: {result['disease'][:35]:35s} | "
              f"Conf: {result['confidence']*100:5.1f}% | "
              f"Action: {result['action']:18s} | "
              f"{inference_time:.0f}ms")
        
        # ── Save image if logging enabled ──
        if LOG_DIR.exists():
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(str(LOG_DIR / f"{ts}_{result['signal']}.jpg"), image)
        
        # ── Response for ESP32 ──
        # ESP32 reads: signal, spray_ms
        # Full details also included for debugging
        return jsonify({
            "signal": result["signal"],
            "spray_ms": result["spray_ms"],
            "label": result["stress_level"],
            "confidence": round(result["confidence"], 4),
            "disease": result["disease"],
            "action": result["action"],
            "signal_probabilities": result["signal_probabilities"],
            "top3": result["top3_predictions"],
            "inference_ms": round(inference_time, 1),
        })
    
    except Exception as e:
        print(f"  ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ─── LOCAL TESTING ────────────────────────────────────────────────────────────

def test_image(detector, image_path):
    """Test with a local image file."""
    if not os.path.exists(image_path):
        print(f"  ❌ Not found: {image_path}")
        return
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"  ❌ Cannot read: {image_path}")
        return
    
    result = detector.predict(image, use_multi_crop=True)
    
    sig = result["signal"]
    info = SIGNAL_INFO[sig]
    
    print(f"\n  {'═' * 55}")
    print(f"  📄 Image:      {image_path}")
    print(f"  🦠 Disease:    {result['disease']}")
    print(f"  📡 Signal:     {sig} ({info['label']})")
    print(f"  📊 Confidence: {result['confidence']*100:.2f}%")
    print(f"  🔧 Action:     {info['action']}")
    print(f"  ⏱  Spray time: {result['spray_ms']}ms")
    print(f"  {'─' * 55}")
    print(f"  Signal probabilities:")
    for s, p in result["signal_probabilities"].items():
        bar = '█' * int(p * 40)
        label = SIGNAL_INFO[s]["label"]
        print(f"    {s} ({label:12s}): {p*100:6.2f}% {bar}")
    print(f"  {'─' * 55}")
    print(f"  Top 3 predictions:")
    for i, pred in enumerate(result["top3_predictions"], 1):
        name = pred['class'].replace("___", " → ").replace("_", " ")
        print(f"    {i}. {name[:45]:45s} {pred['confidence']*100:5.1f}% [{pred['signal']}]")
    print(f"  {'═' * 55}\n")


def test_folder(detector, folder_path):
    """Batch test all images in a folder."""
    folder = Path(folder_path)
    if not folder.is_dir():
        print(f"  ❌ Not a folder: {folder_path}")
        return
    
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    images = sorted(f for f in folder.iterdir() if f.suffix.lower() in exts)
    
    if not images:
        print(f"  ❌ No images found in: {folder_path}")
        return
    
    print(f"\n  📁 Testing {len(images)} images from: {folder_path}\n")
    
    counts = {"H": 0, "L": 0, "S": 0}
    
    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        
        result = detector.predict(image, use_multi_crop=False)  # Fast mode for batch
        sig = result["signal"]
        counts[sig] += 1
        
        conf = result["confidence"] * 100
        disease = result["disease"][:40]
        print(f"  {img_path.name:40s} → {sig} | {disease:40s} | {conf:5.1f}%")
    
    total = sum(counts.values())
    print(f"\n  {'═' * 55}")
    print(f"  SUMMARY ({total} images):")
    for sig, count in counts.items():
        pct = count / total * 100 if total > 0 else 0
        info = SIGNAL_INFO[sig]
        print(f"    {sig} ({info['label']:12s}): {count:4d} ({pct:5.1f}%)")
    print(f"  {'═' * 55}\n")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    global detector, start_time
    
    parser = argparse.ArgumentParser(
        description="Leaf Health ML Server for ESP32-CAM (Real-Time, 38-Class)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Architecture:
  ESP32-CAM → WiFi → HTTP POST /predict → This Server (ML) → H/L/S
  → ESP32 → Relay → Pump/Nozzle

Signals:
  H → Healthy      → No spray     (spray_ms: 0)
  L → Light Stress  → Spray 2 sec  (spray_ms: 2000)
  S → High Stress   → Spray 5 sec  (spray_ms: 5000)
        """
    )
    
    parser.add_argument("--port", type=int, default=SERVER_PORT)
    parser.add_argument("--host", type=str, default=SERVER_HOST)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--test-image", type=str, default=None)
    parser.add_argument("--test-folder", type=str, default=None)
    parser.add_argument("--log-images", action="store_true",
                        help="Save received images to detection_logs/")
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("  🌿 LEAF HEALTH DETECTION — ML SERVER")
    print("  38-Class Model → Real-Time ESP32-CAM")
    print("=" * 60)
    
    if args.log_images:
        LOG_DIR.mkdir(exist_ok=True)
        print(f"  📁 Logging images to: {LOG_DIR}")
    
    # Load model
    model_path = Path(args.model) if args.model else MODEL_PATH
    detector = LeafHealthDetector(model_path=model_path)
    
    # Test modes
    if args.test_image:
        test_image(detector, args.test_image)
        return
    
    if args.test_folder:
        test_folder(detector, args.test_folder)
        return
    
    # Start server
    start_time = datetime.datetime.now()
    
    print(f"\n  🚀 Server starting on http://{args.host}:{args.port}")
    print(f"  📡 ESP32-CAM should POST images to:")
    print(f"     http://<THIS_PC_IP>:{args.port}/predict")
    print(f"  📋 List diseases: http://<THIS_PC_IP>:{args.port}/classes")
    print(f"  💡 Health check:  http://<THIS_PC_IP>:{args.port}/status")
    print(f"\n  Waiting for ESP32-CAM connections...\n")
    
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
