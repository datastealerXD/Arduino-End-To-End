"""
=============================================================================
  LEAF HEALTH DETECTION — IMAGE-BASED CLASSIFICATION
  
  Loads the trained model and classifies leaf images from file paths.
  Outputs the classification signal:
    "H" → Healthy     → No spray
    "L" → Light Stress → Spray 2 seconds
    "S" → High Stress  → Spray 5 seconds
    
  Usage:
    Single image:
      python detect_and_spray.py --image path/to/leaf.jpg
      
    Folder of images:
      python detect_and_spray.py --folder path/to/images/
      
    Interactive mode (enter paths one by one):
      python detect_and_spray.py
=============================================================================
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path

import cv2
import tensorflow as tf


# ─── CONFIGURATION ───────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "leaf_health_model.h5"
MAPPING_PATH = BASE_DIR / "class_mapping.json"

# Signal definitions
SIGNALS = {
    "H": {"label": "HEALTHY",      "action": "No spray",       "color": (0, 200, 0)},
    "L": {"label": "LIGHT STRESS", "action": "Spray 2 seconds", "color": (0, 200, 255)},
    "S": {"label": "HIGH STRESS",  "action": "Spray 5 seconds", "color": (0, 0, 255)},
}


# ─── ML MODEL INFERENCE ──────────────────────────────────────────────────────

class LeafHealthDetector:
    """Loads trained model and performs inference on leaf images."""
    
    def __init__(self, model_path=MODEL_PATH, mapping_path=MAPPING_PATH):
        self.model = None
        self.img_size = 224
        self.categories = {}
        
        self._load_model(model_path)
        self._load_mapping(mapping_path)
    
    def _load_model(self, model_path):
        """Load the trained Keras model."""
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at: {model_path}\n"
                f"Please run train_model.py first to train the model."
            )
        
        print(f"Loading model from: {model_path}")
        self.model = tf.keras.models.load_model(str(model_path))
        print("✅ Model loaded successfully!\n")
    
    def _load_mapping(self, mapping_path):
        """Load class mapping configuration."""
        if mapping_path.exists():
            with open(str(mapping_path), 'r') as f:
                mapping = json.load(f)
            self.categories = mapping.get("categories", {})
            self.img_size = mapping.get("img_size", 224)
            print(f"✅ Class mapping loaded. Image size: {self.img_size}x{self.img_size}")
        else:
            self.categories = {
                "0": {"name": "Healthy",      "signal": "H"},
                "1": {"name": "Light_Stress", "signal": "L"},
                "2": {"name": "High_Stress",  "signal": "S"},
            }
            print("⚠ Using default class mapping (class_mapping.json not found)")
    
    def preprocess_image(self, image):
        """Preprocess image for MobileNetV2 inference."""
        img = cv2.resize(image, (self.img_size, self.img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32)
        img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
        img = np.expand_dims(img, axis=0)
        return img
    
    def predict(self, image):
        """
        Classify a leaf image.
        
        Args:
            image: BGR image (OpenCV format)
            
        Returns:
            dict with keys: signal, label, confidence, all_probs
        """
        processed = self.preprocess_image(image)
        predictions = self.model.predict(processed, verbose=0)[0]
        
        class_idx = np.argmax(predictions)
        confidence = predictions[class_idx]
        
        category = self.categories.get(str(class_idx), {})
        signal = category.get("signal", "H")
        label = category.get("name", "Unknown")
        
        return {
            "signal": signal,
            "label": label,
            "confidence": confidence,
            "all_probs": {
                self.categories[str(i)]["name"]: float(predictions[i])
                for i in range(len(predictions))
            }
        }


# ─── RESULT DISPLAY ──────────────────────────────────────────────────────────

def print_result(image_path, result):
    """Print classification result to console."""
    signal = result["signal"]
    info = SIGNALS[signal]
    
    print(f"\n  {'─' * 50}")
    print(f"  📄 Image:          {image_path}")
    print(f"  🏷  Classification: {info['label']}")
    print(f"  📡 Signal:         {signal}")
    print(f"  📊 Confidence:     {result['confidence'] * 100:.2f}%")
    print(f"  🔧 Spray Action:   {info['action']}")
    print(f"  {'─' * 50}")
    print(f"  Probabilities:")
    for cat, prob in result['all_probs'].items():
        bar = '█' * int(prob * 30)
        print(f"    {cat:15s}: {prob*100:6.2f}% {bar}")
    print()


def show_result_image(image, result, window_title="Result"):
    """Display image with classification overlay using OpenCV."""
    display = image.copy()
    h, w = display.shape[:2]
    signal = result["signal"]
    info = SIGNALS[signal]
    color = info["color"]
    
    # Top bar
    cv2.rectangle(display, (0, 0), (w, 70), (30, 30, 30), -1)
    
    # Status circle
    cv2.circle(display, (30, 35), 16, color, -1)
    cv2.circle(display, (30, 35), 16, (255, 255, 255), 2)
    
    # Text
    text = f"{info['label']} ({result['confidence'] * 100:.1f}%)"
    cv2.putText(display, text, (55, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2, cv2.LINE_AA)
    cv2.putText(display, f"Signal: {signal} | Action: {info['action']}", (55, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    
    # Signal badge
    cv2.rectangle(display, (w - 55, 10), (w - 5, 60), color, -1)
    cv2.putText(display, signal, (w - 45, 47), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (255, 255, 255), 3, cv2.LINE_AA)
    
    cv2.imshow(window_title, display)


# ─── CLASSIFY SINGLE IMAGE ───────────────────────────────────────────────────

def classify_image(detector, image_path, show=True):
    """Classify a single image file and return the signal."""
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return None
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Failed to read image: {image_path}")
        return None
    
    result = detector.predict(image)
    print_result(image_path, result)
    
    if show:
        show_result_image(image, result, f"Result - {Path(image_path).name}")
        print("  Press any key to close the image window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return result["signal"]


# ─── CLASSIFY FOLDER OF IMAGES ───────────────────────────────────────────────

def classify_folder(detector, folder_path):
    """Classify all images in a folder and print summary."""
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        print(f"❌ Folder not found: {folder_path}")
        return
    
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = sorted([
        f for f in folder.iterdir()
        if f.suffix.lower() in extensions
    ])
    
    if not image_files:
        print(f"❌ No images found in: {folder_path}")
        return
    
    print(f"\n{'=' * 60}")
    print(f"  📁 Classifying {len(image_files)} images from: {folder_path}")
    print(f"{'=' * 60}")
    
    summary = {"H": 0, "L": 0, "S": 0}
    results = []
    
    for img_path in image_files:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  ⚠ Skipping unreadable file: {img_path.name}")
            continue
        
        result = detector.predict(image)
        signal = result["signal"]
        summary[signal] += 1
        results.append((img_path.name, result))
        
        info = SIGNALS[signal]
        conf = result["confidence"] * 100
        print(f"  {img_path.name:40s} → {signal} ({info['label']:15s}) {conf:5.1f}%")
    
    # Print summary
    total = sum(summary.values())
    print(f"\n{'=' * 60}")
    print(f"  📊 SUMMARY ({total} images)")
    print(f"{'=' * 60}")
    for sig, count in summary.items():
        info = SIGNALS[sig]
        pct = (count / total * 100) if total > 0 else 0
        bar = '█' * int(pct / 3)
        print(f"  {sig} - {info['label']:15s}: {count:4d} ({pct:5.1f}%) {bar}")
        print(f"      Action: {info['action']}")
    print(f"{'=' * 60}\n")
    
    return results


# ─── INTERACTIVE MODE ─────────────────────────────────────────────────────────

def run_interactive(detector):
    """Interactive mode: enter image paths one by one."""
    print("\n" + "=" * 60)
    print("  🌿 INTERACTIVE MODE")
    print("  Enter image paths to classify. Type 'quit' to exit.")
    print("=" * 60 + "\n")
    
    while True:
        try:
            path = input("  📄 Enter image path (or 'quit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 Goodbye!")
            break
        
        if path.lower() in ('quit', 'exit', 'q'):
            print("\n👋 Goodbye!")
            break
        
        if not path:
            continue
        
        # Remove surrounding quotes if user copied path with quotes
        path = path.strip('"').strip("'")
        
        signal = classify_image(detector, path, show=True)
        if signal:
            info = SIGNALS[signal]
            print(f"  ➡ OUTPUT SIGNAL: {signal}")
            print(f"  ➡ ESP32 ACTION:  {info['action']}\n")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Leaf Health Detection — Image-Based Classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Single image:
    python detect_and_spray.py --image leaf.jpg
    
  Folder of images:
    python detect_and_spray.py --folder path/to/images/
    
  Interactive mode:
    python detect_and_spray.py
    
Output Signals (to be sent to ESP32):
    H → Healthy     → No spray
    L → Light Stress → Spray 2 seconds
    S → High Stress  → Spray 5 seconds
        """
    )
    
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a single image file for classification")
    parser.add_argument("--folder", type=str, default=None,
                        help="Path to a folder of images to classify")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to trained model file (default: leaf_health_model.h5)")
    parser.add_argument("--no-display", action="store_true",
                        help="Disable image display windows")
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("  🌿 LEAF HEALTH DETECTION SYSTEM 🌿")
    print("  Image-Based Classification")
    print("=" * 60)
    print("  Signals: H = Healthy | L = Light Stress | S = High Stress")
    print("=" * 60)
    
    # Load model
    model_path = Path(args.model) if args.model else MODEL_PATH
    detector = LeafHealthDetector(model_path=model_path)
    
    # Run appropriate mode
    if args.image:
        classify_image(detector, args.image, show=not args.no_display)
    elif args.folder:
        classify_folder(detector, args.folder)
    else:
        run_interactive(detector)
    
    print("✅ Done.\n")


if __name__ == "__main__":
    main()
