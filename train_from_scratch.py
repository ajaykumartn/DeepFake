"""
Train a simple CNN from scratch - designed for 32x32 images

Since transfer learning isn't working (images too small), 
let's train a lightweight CNN from scratch.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from sklearn.model_selection import train_test_split
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader


def create_simple_cnn(input_shape=(32, 32, 3)):
    """Create a simple CNN designed for small images."""
    
    model = models.Sequential([
        # Input
        layers.Input(shape=input_shape),
        
        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Classification head
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(2, activation='softmax')
    ])
    
    return model


def augment_image(image):
    """Simple augmentation for 32x32 images."""
    # Random flip
    if np.random.random() > 0.5:
        image = np.fliplr(image)
    
    # Random brightness
    if np.random.random() > 0.5:
        factor = np.random.uniform(0.8, 1.2)
        image = np.clip(image * factor, 0, 255)
    
    return image


def main():
    print("="*80)
    print("TRAINING FROM SCRATCH - SIMPLE CNN FOR 32x32 IMAGES")
    print("="*80)
    
    # Load data
    print("\nLoading data...")
    data_loader = DataLoader(data_dir='DATASET')
    X_train, y_train, _ = data_loader.load_training_data()
    
    print(f"Total samples: {len(X_train)}")
    print(f"Image shape: {X_train[0].shape}")
    
    # Split data
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train,
        test_size=0.15,  # Smaller validation set
        stratify=y_train,
        random_state=42
    )
    
    print(f"Training: {len(X_train_split)}, Validation: {len(X_val_split)}")
    
    # Normalize to [0, 1]
    print("\nNormalizing...")
    X_train_norm = np.array([img.astype('float32') / 255.0 for img in X_train_split])
    X_val_norm = np.array([img.astype('float32') / 255.0 for img in X_val_split])
    
    print(f"Normalized range: [{X_train_norm.min():.3f}, {X_train_norm.max():.3f}]")
    
    # Convert labels
    y_train_cat = keras.utils.to_categorical(y_train_split, 2)
    y_val_cat = keras.utils.to_categorical(y_val_split, 2)
    
    # Create model
    print("\nCreating model...")
    model = create_simple_cnn(input_shape=(32, 32, 3))
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"Total parameters: {model.count_params():,}")
    model.summary()
    
    # Train
    print("\n" + "="*80)
    print("TRAINING")
    print("="*80)
    
    # Data augmentation using ImageDataGenerator
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode='nearest'
    )
    
    callbacks = [
        ModelCheckpoint(
            'models/final_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=15,
            mode='max',
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    history = model.fit(
        datagen.flow(X_train_norm, y_train_cat, batch_size=32),
        validation_data=(X_val_norm, y_val_cat),
        epochs=100,
        steps_per_epoch=len(X_train_norm) // 32,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    print("\n" + "="*80)
    print("FINAL EVALUATION")
    print("="*80)
    
    best_model = keras.models.load_model('models/final_model.h5')
    
    val_loss, val_acc = best_model.evaluate(X_val_norm, y_val_cat, verbose=0)
    train_loss, train_acc = best_model.evaluate(X_train_norm, y_train_cat, verbose=0)
    
    print(f"\nValidation Accuracy: {val_acc*100:.2f}%")
    print(f"Training Accuracy: {train_acc*100:.2f}%")
    print(f"Overfitting Gap: {abs(train_acc - val_acc)*100:.2f}%")
    
    # Save history
    history_data = {
        'loss': [float(x) for x in history.history['loss']],
        'accuracy': [float(x) for x in history.history['accuracy']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'final_metrics': {
            'val_accuracy': float(val_acc),
            'train_accuracy': float(train_acc)
        }
    }
    
    with open('models/training_history.json', 'w') as f:
        json.dump(history_data, f, indent=2)
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"Model saved: models/final_model.h5")
    print(f"Validation Accuracy: {val_acc*100:.2f}%")
    
    if val_acc >= 0.90:
        print("\n🎉 EXCELLENT: 90%+ ACCURACY!")
    elif val_acc >= 0.80:
        print("\n✓ GREAT: 80%+ ACCURACY!")
    elif val_acc >= 0.70:
        print("\n✓ GOOD: 70%+ ACCURACY!")
    elif val_acc >= 0.60:
        print("\n✓ ACCEPTABLE: 60%+ ACCURACY!")
    else:
        print("\n⚠ Below 60% - consider different approach")
    
    return best_model


if __name__ == "__main__":
    try:
        model = main()
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
