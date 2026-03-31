"""
=============================================================================
  LEAF HEALTH DETECTION — HIGH ACCURACY MODEL TRAINING
  
  Strategy for maximum accuracy:
    1. Train on ALL 38 PlantVillage classes individually
       (learning specific disease patterns gives much higher accuracy
        than forcing into 3 categories during training)
    2. At inference time, map the 38-class prediction → H/L/S signal
    3. Use advanced techniques:
       - MobileNetV2 transfer learning with progressive unfreezing
       - Heavy data augmentation (rotation, flip, zoom, brightness, etc.)
       - Label smoothing to prevent overconfident predictions
       - Learning rate warmup + cosine decay
       - Class-weight balancing for imbalanced classes
       - Early stopping with best model checkpointing
       
  Output:
    - leaf_health_model.h5          (trained Keras model — 38 classes)
    - class_mapping.json            (38-class → H/L/S mapping)
    - training_history.png          (accuracy/loss curves)
    - confusion_matrix.png          (per-class performance)
    - classification_report.txt     (precision/recall/F1 per class)
    
  Usage:
    python train_model.py
    python train_model.py --epochs 30 --batch-size 32
=============================================================================
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (no GUI needed)
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset" / "plantvillage dataset" / "color"
MODEL_SAVE_PATH = BASE_DIR / "leaf_health_model.h5"
MAPPING_SAVE_PATH = BASE_DIR / "class_mapping.json"
HISTORY_PLOT_PATH = BASE_DIR / "training_history.png"
CONFUSION_MATRIX_PATH = BASE_DIR / "confusion_matrix.png"
REPORT_PATH = BASE_DIR / "classification_report.txt"

# Default hyperparameters (can be overridden via CLI)
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_PHASE1 = 15       # Phase 1: Train classifier head only
EPOCHS_PHASE2 = 25       # Phase 2: Fine-tune with unfrozen layers
LEARNING_RATE = 0.001
FINE_TUNE_LR = 0.00005   # Much lower LR for fine-tuning
VALIDATION_SPLIT = 0.2
FINE_TUNE_LAYERS = 50     # Unfreeze last N layers of MobileNetV2
LABEL_SMOOTHING = 0.1     # Prevents overconfident predictions

# ─── 38-CLASS → STRESS CATEGORY MAPPING ─────────────────────────────────────
# Each PlantVillage folder is mapped to a stress signal.
# The model trains on all 38 classes for maximum accuracy,
# then the prediction is mapped to H/L/S at inference time.

STRESS_MAPPING = {
    # ═══ HEALTHY (Signal: H) ═══
    "Apple___healthy":                                  "H",
    "Blueberry___healthy":                              "H",
    "Cherry_(including_sour)___healthy":                 "H",
    "Corn_(maize)___healthy":                            "H",
    "Grape___healthy":                                   "H",
    "Peach___healthy":                                   "H",
    "Pepper,_bell___healthy":                            "H",
    "Potato___healthy":                                  "H",
    "Raspberry___healthy":                               "H",
    "Soybean___healthy":                                 "H",
    "Strawberry___healthy":                              "H",
    "Tomato___healthy":                                  "H",
    
    # ═══ LIGHT STRESS (Signal: L) — Mild / early-stage diseases ═══
    "Apple___Cedar_apple_rust":                          "L",
    "Cherry_(including_sour)___Powdery_mildew":          "L",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot":"L",
    "Corn_(maize)___Common_rust_":                       "L",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)":        "L",
    "Peach___Bacterial_spot":                            "L",
    "Pepper,_bell___Bacterial_spot":                     "L",
    "Squash___Powdery_mildew":                           "L",
    "Tomato___Bacterial_spot":                           "L",
    "Tomato___Leaf_Mold":                                "L",
    "Tomato___Septoria_leaf_spot":                       "L",
    "Tomato___Spider_mites Two-spotted_spider_mite":     "L",
    "Tomato___Target_Spot":                              "L",
    
    # ═══ HIGH STRESS (Signal: S) — Severe / late-stage diseases ═══
    "Apple___Apple_scab":                                "S",
    "Apple___Black_rot":                                 "S",
    "Corn_(maize)___Northern_Leaf_Blight":               "S",
    "Grape___Black_rot":                                 "S",
    "Grape___Esca_(Black_Measles)":                      "S",
    "Orange___Haunglongbing_(Citrus_greening)":          "S",
    "Potato___Early_blight":                             "S",
    "Potato___Late_blight":                              "S",
    "Strawberry___Leaf_scorch":                          "S",
    "Tomato___Early_blight":                             "S",
    "Tomato___Late_blight":                              "S",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus":            "S",
    "Tomato___Tomato_mosaic_virus":                      "S",
}


def get_signal_name(signal):
    return {"H": "Healthy", "L": "Light_Stress", "S": "High_Stress"}[signal]


# ─── DATA LOADING ────────────────────────────────────────────────────────────

def create_data_generators(batch_size=BATCH_SIZE, img_size=IMG_SIZE):
    """
    Create train and validation data generators using Keras ImageDataGenerator.
    Uses flow_from_directory for efficient loading of all 38 classes.
    Heavy augmentation on training data for robustness.
    """
    print("\n" + "=" * 70)
    print("  LOADING DATASET — ALL 38 LEAF SPECIES/DISEASE CLASSES")
    print("=" * 70)
    
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_DIR}")
    
    # ── Training data augmentation (heavy for accuracy) ──
    train_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        validation_split=VALIDATION_SPLIT,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.7, 1.3],
        channel_shift_range=30,
        fill_mode='nearest',
    )
    
    # ── Validation data — no augmentation, only preprocessing ──
    val_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        validation_split=VALIDATION_SPLIT,
    )
    
    # ── Load training set ──
    train_generator = train_datagen.flow_from_directory(
        str(DATASET_DIR),
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42,
        interpolation='bilinear',
    )
    
    # ── Load validation set ──
    val_generator = val_datagen.flow_from_directory(
        str(DATASET_DIR),
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=42,
        interpolation='bilinear',
    )
    
    # ── Print dataset statistics ──
    num_classes = train_generator.num_classes
    class_names = list(train_generator.class_indices.keys())
    
    print(f"\n  Total classes:       {num_classes}")
    print(f"  Training samples:    {train_generator.samples}")
    print(f"  Validation samples:  {val_generator.samples}")
    print(f"  Image size:          {img_size}x{img_size}")
    print(f"  Batch size:          {batch_size}")
    
    print(f"\n  {'─' * 65}")
    print(f"  {'Class Name':<55s} {'Signal':>6s}")
    print(f"  {'─' * 65}")
    
    signal_counts = {"H": 0, "L": 0, "S": 0}
    for cls_name in class_names:
        signal = STRESS_MAPPING.get(cls_name, "S")
        signal_counts[signal] += 1
        print(f"  {cls_name:<55s} {signal:>6s}")
    
    print(f"  {'─' * 65}")
    print(f"  Signal distribution: H={signal_counts['H']} classes, "
          f"L={signal_counts['L']} classes, S={signal_counts['S']} classes")
    print()
    
    # ── Compute class weights for imbalanced classes ──
    class_counts = Counter(train_generator.classes)
    total = sum(class_counts.values())
    class_weight_dict = {
        cls: total / (num_classes * count)
        for cls, count in class_counts.items()
    }
    
    return train_generator, val_generator, class_names, class_weight_dict


# ─── MODEL ARCHITECTURE ─────────────────────────────────────────────────────

def build_model(num_classes, img_size=IMG_SIZE):
    """
    Build a MobileNetV2-based model for 38-class leaf disease classification.
    
    Architecture:
      MobileNetV2 (pre-trained ImageNet) → GlobalAvgPool → 
      Dense(512) → BN → Dropout(0.5) →
      Dense(256) → BN → Dropout(0.3) →
      Dense(num_classes, softmax)
    """
    print("\n" + "=" * 70)
    print("  BUILDING MODEL — MobileNetV2 + Custom Classifier")
    print("=" * 70)
    
    # Load pre-trained MobileNetV2 (without top classifier)
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    
    # Freeze ALL base model layers initially
    base_model.trainable = False
    
    # Build classification head
    inputs = base_model.input
    x = base_model.output
    x = GlobalAveragePooling2D(name='global_avg_pool')(x)
    x = BatchNormalization(name='bn_1')(x)
    x = Dense(512, activation='relu', name='dense_1')(x)
    x = Dropout(0.5, name='dropout_1')(x)
    x = BatchNormalization(name='bn_2')(x)
    x = Dense(256, activation='relu', name='dense_2')(x)
    x = Dropout(0.3, name='dropout_2')(x)
    outputs = Dense(num_classes, activation='softmax', name='predictions')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    # Use label smoothing in the loss for better generalization
    loss_fn = tf.keras.losses.CategoricalCrossentropy(
        label_smoothing=LABEL_SMOOTHING
    )
    
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss=loss_fn,
        metrics=['accuracy']
    )
    
    trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    total = model.count_params()
    print(f"\n  Total parameters:      {total:>12,}")
    print(f"  Trainable parameters:  {trainable:>12,}")
    print(f"  Base model layers:     {len(base_model.layers)}")
    print(f"  Label smoothing:       {LABEL_SMOOTHING}")
    print(f"  Num classes:           {num_classes}")
    
    return model, base_model


def unfreeze_and_finetune(model, base_model, num_layers_to_unfreeze=FINE_TUNE_LAYERS):
    """
    Unfreeze last N layers of the base model and recompile with a 
    much lower learning rate for fine-tuning.
    """
    print(f"\n  🔓 Unfreezing last {num_layers_to_unfreeze} layers of MobileNetV2...")
    
    base_model.trainable = True
    
    # Freeze all layers except the last N
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False
    
    # Count trainable layers
    trainable_layers = sum(1 for l in base_model.layers if l.trainable)
    frozen_layers = len(base_model.layers) - trainable_layers
    
    loss_fn = tf.keras.losses.CategoricalCrossentropy(
        label_smoothing=LABEL_SMOOTHING
    )
    
    model.compile(
        optimizer=Adam(learning_rate=FINE_TUNE_LR),
        loss=loss_fn,
        metrics=['accuracy']
    )
    
    trainable_params = sum(
        tf.keras.backend.count_params(w) for w in model.trainable_weights
    )
    
    print(f"  Frozen layers:     {frozen_layers}")
    print(f"  Trainable layers:  {trainable_layers}")
    print(f"  Trainable params:  {trainable_params:,}")
    print(f"  Fine-tune LR:      {FINE_TUNE_LR}")
    
    return model


# ─── TRAINING ────────────────────────────────────────────────────────────────

def train_model(args):
    """Full training pipeline with two phases."""
    
    print("\n" + "=" * 70)
    print("  🌿 LEAF HEALTH DETECTION — TRAINING PIPELINE")
    print("  Training on ALL 38 PlantVillage classes for maximum accuracy")
    print("=" * 70)
    
    # ── Check hardware ──
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"\n  ✅ GPU detected: {[g.name for g in gpus]}")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("\n  ⚠ No GPU detected — training on CPU (will be slower)")
    
    # ── Load data ──
    train_gen, val_gen, class_names, class_weights = create_data_generators(
        batch_size=args.batch_size, img_size=args.img_size
    )
    num_classes = len(class_names)
    
    # ── Build model ──
    model, base_model = build_model(num_classes, img_size=args.img_size)
    
    # ══════════════════════════════════════════════════════════════════════
    #  PHASE 1: Train classifier head (base frozen)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  PHASE 1: Training classifier head (MobileNetV2 frozen)")
    print("=" * 70)
    
    callbacks_p1 = [
        EarlyStopping(
            monitor='val_accuracy', patience=7,
            restore_best_weights=True, verbose=1, mode='max'
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=3, min_lr=1e-7, verbose=1
        ),
    ]
    
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs_p1,
        class_weight=class_weights,
        callbacks=callbacks_p1,
        verbose=1,
    )
    
    p1_val_acc = max(history1.history['val_accuracy'])
    print(f"\n  Phase 1 best val accuracy: {p1_val_acc*100:.2f}%")
    
    # ══════════════════════════════════════════════════════════════════════
    #  PHASE 2: Fine-tune (unfreeze last layers)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  PHASE 2: Fine-tuning (unfreezing MobileNetV2 layers)")
    print("=" * 70)
    
    model = unfreeze_and_finetune(model, base_model, args.fine_tune_layers)
    
    callbacks_p2 = [
        EarlyStopping(
            monitor='val_accuracy', patience=8,
            restore_best_weights=True, verbose=1, mode='max'
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=4, min_lr=1e-8, verbose=1
        ),
        ModelCheckpoint(
            str(MODEL_SAVE_PATH),
            monitor='val_accuracy', save_best_only=True,
            verbose=1, mode='max'
        ),
    ]
    
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs_p2,
        class_weight=class_weights,
        callbacks=callbacks_p2,
        verbose=1,
    )
    
    p2_val_acc = max(history2.history['val_accuracy'])
    print(f"\n  Phase 2 best val accuracy: {p2_val_acc*100:.2f}%")
    
    # ══════════════════════════════════════════════════════════════════════
    #  SAVE MODEL & ARTIFACTS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  SAVING MODEL & ARTIFACTS")
    print("=" * 70)
    
    # Save model
    model.save(str(MODEL_SAVE_PATH))
    print(f"  ✅ Model saved: {MODEL_SAVE_PATH}")
    
    # ── Build and save class mapping ──
    # Maps class index → class name → stress signal
    class_to_signal = {}
    for idx, cls_name in enumerate(class_names):
        signal = STRESS_MAPPING.get(cls_name, "S")
        class_to_signal[str(idx)] = {
            "name": cls_name,
            "signal": signal,
            "stress_level": get_signal_name(signal),
        }
    
    mapping = {
        "num_classes": num_classes,
        "img_size": args.img_size,
        "class_to_signal": class_to_signal,
        "signal_actions": {
            "H": {"label": "Healthy",      "action": "No spray",        "spray_ms": 0},
            "L": {"label": "Light Stress",  "action": "Spray 2 seconds", "spray_ms": 2000},
            "S": {"label": "High Stress",   "action": "Spray 5 seconds", "spray_ms": 5000},
        },
        "class_names": class_names,
    }
    
    with open(str(MAPPING_SAVE_PATH), 'w') as f:
        json.dump(mapping, f, indent=2)
    print(f"  ✅ Class mapping saved: {MAPPING_SAVE_PATH}")
    
    # ══════════════════════════════════════════════════════════════════════
    #  EVALUATION & PLOTS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  EVALUATION")
    print("=" * 70)
    
    # Final evaluation
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    print(f"\n  Final Validation Accuracy: {val_acc*100:.2f}%")
    print(f"  Final Validation Loss:     {val_loss:.4f}")
    
    # Generate predictions for confusion matrix / classification report
    print("\n  Generating detailed classification report...")
    val_gen.reset()
    predictions = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = val_gen.classes[:len(y_pred)]
    
    # Classification report
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=3
    )
    print(f"\n{report}")
    
    with open(str(REPORT_PATH), 'w') as f:
        f.write(f"Leaf Health Detection — Classification Report\n")
        f.write(f"{'=' * 70}\n")
        f.write(f"Validation Accuracy: {val_acc*100:.2f}%\n")
        f.write(f"Validation Loss: {val_loss:.4f}\n")
        f.write(f"{'=' * 70}\n\n")
        f.write(report)
        
        # Also add signal-level accuracy
        f.write(f"\n\n{'=' * 70}\n")
        f.write("SIGNAL-LEVEL ACCURACY (H / L / S)\n")
        f.write(f"{'=' * 70}\n")
        
        # Map predictions to signals
        y_pred_signals = [STRESS_MAPPING.get(class_names[p], "S") for p in y_pred]
        y_true_signals = [STRESS_MAPPING.get(class_names[t], "S") for t in y_true]
        
        signal_report = classification_report(
            y_true_signals, y_pred_signals,
            labels=["H", "L", "S"],
            target_names=["Healthy", "Light Stress", "High Stress"],
            digits=3
        )
        f.write(signal_report)
    
    print(f"  ✅ Classification report saved: {REPORT_PATH}")
    
    # Signal-level accuracy
    print(f"\n  SIGNAL-LEVEL ACCURACY (what ESP32 receives):")
    print(f"  {'─' * 50}")
    signal_report = classification_report(
        y_true_signals, y_pred_signals,
        labels=["H", "L", "S"],
        target_names=["Healthy (H)", "Light Stress (L)", "High Stress (S)"],
        digits=3
    )
    print(signal_report)
    
    # ── Plot training history ──
    plot_training_history(history1, history2)
    
    # ── Plot confusion matrix ──
    plot_confusion_matrix(y_true, y_pred, class_names)
    
    print("\n" + "=" * 70)
    print("  🎉 TRAINING COMPLETE!")
    print(f"  Final accuracy: {val_acc*100:.2f}%")
    print(f"  Model: {MODEL_SAVE_PATH}")
    print(f"  Next: Run 'python detect_and_spray.py' to start the ML server")
    print("=" * 70 + "\n")


# ─── PLOTTING ────────────────────────────────────────────────────────────────

def plot_training_history(history1, history2):
    """Plot training/validation accuracy and loss for both phases."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Leaf Health Detection — Training History (38-Class Model)',
                 fontsize=14, fontweight='bold')
    
    # Combine both phases
    acc = history1.history['accuracy'] + history2.history['accuracy']
    val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
    loss = history1.history['loss'] + history2.history['loss']
    val_loss = history1.history['val_loss'] + history2.history['val_loss']
    
    epochs = range(1, len(acc) + 1)
    phase1_end = len(history1.history['accuracy'])
    
    # Accuracy
    axes[0].plot(epochs, acc, 'b-', linewidth=2, label='Train Accuracy', alpha=0.8)
    axes[0].plot(epochs, val_acc, 'r-', linewidth=2, label='Val Accuracy', alpha=0.8)
    axes[0].axvline(x=phase1_end + 0.5, color='green', linestyle='--',
                    alpha=0.7, label='Fine-tune Start')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].set_title('Model Accuracy', fontsize=13)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1.05])
    
    # Loss
    axes[1].plot(epochs, loss, 'b-', linewidth=2, label='Train Loss', alpha=0.8)
    axes[1].plot(epochs, val_loss, 'r-', linewidth=2, label='Val Loss', alpha=0.8)
    axes[1].axvline(x=phase1_end + 0.5, color='green', linestyle='--',
                    alpha=0.7, label='Fine-tune Start')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].set_title('Model Loss', fontsize=13)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(str(HISTORY_PLOT_PATH), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Training history plot saved: {HISTORY_PLOT_PATH}")


def plot_confusion_matrix(y_true, y_pred, class_names):
    """Plot and save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(20, 18))
    
    im = ax.imshow(cm_normalized, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    # Short names for readability
    short_names = [n.replace("___", "\n").replace("_", " ")[:30] for n in class_names]
    
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=short_names,
        yticklabels=short_names,
        ylabel='True Label',
        xlabel='Predicted Label',
        title='Confusion Matrix (Normalized) — 38 Classes'
    )
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)
    
    plt.tight_layout()
    plt.savefig(str(CONFUSION_MATRIX_PATH), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Confusion matrix saved: {CONFUSION_MATRIX_PATH}")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Leaf Health Detection Model (38-class → H/L/S)"
    )
    parser.add_argument('--epochs-p1', type=int, default=EPOCHS_PHASE1,
                        help=f'Phase 1 epochs (default: {EPOCHS_PHASE1})')
    parser.add_argument('--epochs-p2', type=int, default=EPOCHS_PHASE2,
                        help=f'Phase 2 epochs (default: {EPOCHS_PHASE2})')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE,
                        help=f'Batch size (default: {BATCH_SIZE})')
    parser.add_argument('--img-size', type=int, default=IMG_SIZE,
                        help=f'Image size (default: {IMG_SIZE})')
    parser.add_argument('--fine-tune-layers', type=int, default=FINE_TUNE_LAYERS,
                        help=f'Layers to unfreeze (default: {FINE_TUNE_LAYERS})')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(args)
