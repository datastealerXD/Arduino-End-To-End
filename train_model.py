"""
=============================================================================
  LEAF HEALTH DETECTION - MODEL TRAINING SCRIPT
  
  Trains a MobileNetV2-based CNN on PlantVillage dataset to classify
  leaf images into 3 categories:
    - Healthy   (Signal: H)
    - Light Stress (Signal: L)  
    - High Stress  (Signal: S)
    
  Output:
    - leaf_health_model.h5       (trained Keras model)
    - class_mapping.json         (label encoding info)
    - training_history.png       (accuracy/loss plots)
=============================================================================
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

# Paths
BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset" / "plantvillage dataset" / "color"
MODEL_SAVE_PATH = BASE_DIR / "leaf_health_model.h5"
MAPPING_SAVE_PATH = BASE_DIR / "class_mapping.json"
HISTORY_PLOT_PATH = BASE_DIR / "training_history.png"

# Hyperparameters
IMG_SIZE = 224          # MobileNetV2 default input
BATCH_SIZE = 32
EPOCHS = 25             # EarlyStopping will handle over-training
LEARNING_RATE = 0.0001
VALIDATION_SPLIT = 0.2
FINE_TUNE_LAYERS = 30   # Unfreeze last N layers of MobileNetV2

# ─── DISEASE → STRESS CATEGORY MAPPING ───────────────────────────────────────
# Every PlantVillage folder name is mapped to one of 3 categories

HEALTHY_KEYWORDS = ["healthy"]

LIGHT_STRESS_KEYWORDS = [
    "Powdery_mildew",
    "Cedar_apple_rust",
    "Leaf_Mold",
    "Spider_mites",
    "Cercospora_leaf_spot",
    "Common_rust",
    "Septoria_leaf_spot",
    "Bacterial_spot",
]

HIGH_STRESS_KEYWORDS = [
    "Black_rot",
    "Apple_scab",
    "Late_blight",
    "Early_blight",
    "Leaf_scorch",
    "Target_Spot",
    "Yellow_Leaf_Curl_Virus",
    "mosaic_virus",
    "Esca",
    "Black_Measles",
    "Leaf_blight",
    "Isariopsis",
    "Haunglongbing",
    "Citrus_greening",
    "Northern_Leaf_Blight",
    "Squash___Powdery_mildew",  # Squash powdery mildew is severe
]

# Category labels and signal mapping
CATEGORIES = {
    0: {"name": "Healthy",      "signal": "H"},
    1: {"name": "Light_Stress", "signal": "L"},
    2: {"name": "High_Stress",  "signal": "S"},
}


def classify_folder(folder_name: str) -> int:
    """Map a PlantVillage folder name to a stress category (0, 1, or 2)."""
    
    # Check healthy first
    for keyword in HEALTHY_KEYWORDS:
        if keyword.lower() in folder_name.lower():
            return 0  # Healthy
    
    # Check high stress (check before light stress since some keywords overlap)
    for keyword in HIGH_STRESS_KEYWORDS:
        if keyword.lower() in folder_name.lower():
            return 2  # High stress
    
    # Check light stress
    for keyword in LIGHT_STRESS_KEYWORDS:
        if keyword.lower() in folder_name.lower():
            return 1  # Light stress
    
    # Default: anything unmatched → High stress (safe default)
    print(f"  ⚠ Unmatched folder '{folder_name}' → defaulting to High Stress")
    return 2


def load_and_prepare_dataset():
    """
    Load images from PlantVillage dataset, re-label each image into 
    one of 3 stress categories, and create train/val generators.
    """
    print("\n" + "=" * 60)
    print("  LOADING DATASET")
    print("=" * 60)
    
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}\n"
            f"Please place the PlantVillage color dataset there."
        )
    
    # Collect all image paths and their mapped labels
    image_paths = []
    labels = []
    category_counts = {0: 0, 1: 0, 2: 0}
    
    folders = sorted([f for f in DATASET_DIR.iterdir() if f.is_dir()])
    print(f"\nFound {len(folders)} disease/healthy folders\n")
    
    for folder in folders:
        category = classify_folder(folder.name)
        cat_name = CATEGORIES[category]["name"]
        
        images_in_folder = list(folder.glob("*.jpg")) + \
                           list(folder.glob("*.JPG")) + \
                           list(folder.glob("*.png")) + \
                           list(folder.glob("*.PNG")) + \
                           list(folder.glob("*.jpeg"))
        
        count = len(images_in_folder)
        category_counts[category] += count
        print(f"  {folder.name:55s} → {cat_name:15s} ({count} images)")
        
        for img_path in images_in_folder:
            image_paths.append(str(img_path))
            labels.append(category)
    
    print(f"\n{'─' * 60}")
    print(f"  Total images: {len(image_paths)}")
    for cat_id, info in CATEGORIES.items():
        print(f"    {info['name']:15s}: {category_counts[cat_id]:6d} images")
    print(f"{'─' * 60}\n")
    
    # Convert to numpy arrays
    image_paths = np.array(image_paths)
    labels = np.array(labels)
    
    # Shuffle
    indices = np.arange(len(image_paths))
    np.random.seed(42)
    np.random.shuffle(indices)
    image_paths = image_paths[indices]
    labels = labels[indices]
    
    # Split into train/val
    split_idx = int(len(image_paths) * (1 - VALIDATION_SPLIT))
    train_paths, val_paths = image_paths[:split_idx], image_paths[split_idx:]
    train_labels, val_labels = labels[:split_idx], labels[split_idx:]
    
    print(f"  Training samples:   {len(train_paths)}")
    print(f"  Validation samples: {len(val_paths)}")
    
    # Compute class weights to handle imbalance
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    class_weight_dict = {i: w for i, w in enumerate(class_weights)}
    print(f"  Class weights: {class_weight_dict}\n")
    
    return train_paths, train_labels, val_paths, val_labels, class_weight_dict


class LeafDataGenerator(tf.keras.utils.Sequence):
    """Custom data generator that loads images and applies augmentation."""
    
    def __init__(self, image_paths, labels, batch_size, img_size, augment=False):
        self.image_paths = image_paths
        self.labels = labels
        self.batch_size = batch_size
        self.img_size = img_size
        self.augment = augment
        self.indices = np.arange(len(self.image_paths))
        
        if augment:
            self.augmentor = ImageDataGenerator(
                rotation_range=30,
                width_shift_range=0.2,
                height_shift_range=0.2,
                horizontal_flip=True,
                vertical_flip=True,
                zoom_range=0.2,
                brightness_range=[0.8, 1.2],
                fill_mode='nearest'
            )
    
    def __len__(self):
        return int(np.ceil(len(self.image_paths) / self.batch_size))
    
    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_images = []
        batch_labels = []
        
        for i in batch_indices:
            # Load and preprocess image
            img = tf.keras.preprocessing.image.load_img(
                self.image_paths[i],
                target_size=(self.img_size, self.img_size)
            )
            img_array = tf.keras.preprocessing.image.img_to_array(img)
            
            # Apply augmentation
            if self.augment:
                img_array = self.augmentor.random_transform(img_array)
            
            # MobileNetV2 preprocessing (scale to [-1, 1])
            img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
            
            batch_images.append(img_array)
            batch_labels.append(self.labels[i])
        
        return np.array(batch_images), tf.keras.utils.to_categorical(
            np.array(batch_labels), num_classes=3
        )
    
    def on_epoch_end(self):
        if self.augment:
            np.random.shuffle(self.indices)


def build_model():
    """
    Build a MobileNetV2-based transfer learning model for 3-class classification.
    """
    print("\n" + "=" * 60)
    print("  BUILDING MODEL")
    print("=" * 60)
    
    # Load MobileNetV2 pre-trained on ImageNet (no top classifier)
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Freeze base model layers initially
    base_model.trainable = False
    
    # Build classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = BatchNormalization()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(3, activation='softmax', name='prediction')(x)
    
    model = Model(inputs=base_model.input, outputs=output)
    
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    total_params = model.count_params()
    trainable_params = sum([
        tf.keras.backend.count_params(w) for w in model.trainable_weights
    ])
    print(f"\n  Total parameters:     {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Base model layers:    {len(base_model.layers)}")
    
    return model, base_model


def fine_tune_model(model, base_model):
    """Unfreeze last N layers of base model and recompile with lower LR."""
    print(f"\n  Fine-tuning: Unfreezing last {FINE_TUNE_LAYERS} layers...")
    
    base_model.trainable = True
    for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE / 10),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    trainable_params = sum([
        tf.keras.backend.count_params(w) for w in model.trainable_weights
    ])
    print(f"  Trainable parameters after fine-tune: {trainable_params:,}")
    
    return model


def plot_training_history(history1, history2=None):
    """Plot training/validation accuracy and loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Leaf Health Detection — Training History', fontsize=14, fontweight='bold')
    
    # Combine histories if fine-tuning was done
    acc = history1.history['accuracy']
    val_acc = history1.history['val_accuracy']
    loss = history1.history['loss']
    val_loss = history1.history['val_loss']
    
    if history2:
        acc += history2.history['accuracy']
        val_acc += history2.history['val_accuracy']
        loss += history2.history['loss']
        val_loss += history2.history['val_loss']
    
    epochs_range = range(1, len(acc) + 1)
    
    # Accuracy plot
    ax1.plot(epochs_range, acc, 'b-', linewidth=2, label='Training Accuracy')
    ax1.plot(epochs_range, val_acc, 'r-', linewidth=2, label='Validation Accuracy')
    if history2:
        ft_start = len(history1.history['accuracy']) + 1
        ax1.axvline(x=ft_start, color='green', linestyle='--', label='Fine-tuning Start')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Loss plot
    ax2.plot(epochs_range, loss, 'b-', linewidth=2, label='Training Loss')
    ax2.plot(epochs_range, val_loss, 'r-', linewidth=2, label='Validation Loss')
    if history2:
        ax2.axvline(x=ft_start, color='green', linestyle='--', label='Fine-tuning Start')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Model Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(str(HISTORY_PLOT_PATH), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  📊 Training history plot saved to: {HISTORY_PLOT_PATH}")


def train():
    """Main training pipeline."""
    print("\n" + "=" * 60)
    print("  🌿 LEAF HEALTH DETECTION — TRAINING PIPELINE 🌿")
    print("=" * 60)
    
    # Check GPU availability
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"\n  ✅ GPU detected: {gpus}")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("\n  ⚠ No GPU detected. Training on CPU (slower).")
    
    # ── Step 1: Load dataset ──
    train_paths, train_labels, val_paths, val_labels, class_weights = \
        load_and_prepare_dataset()
    
    # Create data generators
    train_gen = LeafDataGenerator(
        train_paths, train_labels, BATCH_SIZE, IMG_SIZE, augment=True
    )
    val_gen = LeafDataGenerator(
        val_paths, val_labels, BATCH_SIZE, IMG_SIZE, augment=False
    )
    
    # ── Step 2: Build model ──
    model, base_model = build_model()
    
    # ── Step 3: Phase 1 Training (frozen base) ──
    print("\n" + "=" * 60)
    print("  PHASE 1: TRAINING (Frozen Base)")
    print("=" * 60)
    
    callbacks_phase1 = [
        EarlyStopping(
            monitor='val_accuracy', patience=5,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=3, min_lr=1e-7, verbose=1
        ),
    ]
    
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks_phase1,
        verbose=1
    )
    
    # ── Step 4: Phase 2 Fine-tuning ──
    print("\n" + "=" * 60)
    print("  PHASE 2: FINE-TUNING")
    print("=" * 60)
    
    model = fine_tune_model(model, base_model)
    
    callbacks_phase2 = [
        EarlyStopping(
            monitor='val_accuracy', patience=5,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=3, min_lr=1e-8, verbose=1
        ),
        ModelCheckpoint(
            str(MODEL_SAVE_PATH),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
    ]
    
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks_phase2,
        verbose=1
    )
    
    # ── Step 5: Save model & artifacts ──
    print("\n" + "=" * 60)
    print("  SAVING MODEL & ARTIFACTS")
    print("=" * 60)
    
    model.save(str(MODEL_SAVE_PATH))
    print(f"  ✅ Model saved to: {MODEL_SAVE_PATH}")
    
    # Save class mapping
    mapping = {
        "categories": {str(k): v for k, v in CATEGORIES.items()},
        "signal_to_action": {
            "H": "No spray (Healthy)",
            "L": "Spray for 2 seconds (Light Stress)",
            "S": "Spray for 5 seconds (High Stress)",
        },
        "img_size": IMG_SIZE,
    }
    with open(str(MAPPING_SAVE_PATH), 'w') as f:
        json.dump(mapping, f, indent=2)
    print(f"  ✅ Class mapping saved to: {MAPPING_SAVE_PATH}")
    
    # Plot training history
    plot_training_history(history1, history2)
    
    # Final evaluation
    print("\n" + "=" * 60)
    print("  FINAL EVALUATION")
    print("=" * 60)
    
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    print(f"  Validation Accuracy: {val_acc * 100:.2f}%")
    print(f"  Validation Loss:     {val_loss:.4f}")
    
    print("\n  🎉 Training complete! You can now run detect_and_spray.py")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    train()
