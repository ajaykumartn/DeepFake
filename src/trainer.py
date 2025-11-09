"""
Training manager module for deepfake detection system.
Orchestrates model training with monitoring, callbacks, and two-phase training strategy.
"""

import logging
import os
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    TensorBoard,
    Callback
)
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def configure_gpu_memory_growth():
    """
    Configure GPU memory growth to prevent TensorFlow from allocating all GPU memory at once.
    This allows multiple processes to share GPU memory and prevents OOM errors.
    """
    try:
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info(f"✓ GPU memory growth enabled for {len(gpus)} GPU(s)")
            logger.info(f"  GPUs: {[gpu.name for gpu in gpus]}")
        else:
            logger.info("No GPUs detected, running on CPU")
    except RuntimeError as e:
        logger.warning(f"Failed to configure GPU memory growth: {e}")


def enable_mixed_precision():
    """
    Enable mixed precision training (float16/float32) for faster computation and reduced memory usage.
    Uses TensorFlow Automatic Mixed Precision (AMP).
    
    Benefits:
    - 2-3x faster training on modern GPUs (Volta, Turing, Ampere architectures)
    - ~50% reduction in memory usage
    - Maintains model accuracy through loss scaling
    """
    try:
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)
        logger.info("✓ Mixed precision training enabled (float16)")
        logger.info(f"  Compute dtype: {policy.compute_dtype}")
        logger.info(f"  Variable dtype: {policy.variable_dtype}")
        return True
    except Exception as e:
        logger.warning(f"Failed to enable mixed precision: {e}")
        logger.info("Continuing with default float32 precision")
        return False


def disable_mixed_precision():
    """
    Disable mixed precision training and revert to float32.
    """
    try:
        policy = tf.keras.mixed_precision.Policy('float32')
        tf.keras.mixed_precision.set_global_policy(policy)
        logger.info("Mixed precision disabled, using float32")
    except Exception as e:
        logger.warning(f"Failed to disable mixed precision: {e}")


class TrainingManager:
    """
    TrainingManager class for orchestrating model training.
    
    Handles training loop, validation monitoring, callbacks, checkpointing,
    and two-phase training strategy (frozen backbone -> fine-tuning).
    """
    
    def __init__(self, 
                 model: keras.Model,
                 save_dir: str = './models',
                 random_seed: int = 42,
                 use_mixed_precision: bool = True,
                 enable_gpu_memory_growth: bool = True):
        """
        Initialize TrainingManager with model and configuration.
        
        Args:
            model: Compiled Keras model to train
            save_dir: Directory to save model checkpoints and logs
            random_seed: Random seed for reproducibility
            use_mixed_precision: Enable mixed precision training (float16) for faster computation
            enable_gpu_memory_growth: Enable GPU memory growth to prevent OOM errors
        """
        self.model = model
        self.save_dir = Path(save_dir)
        self.random_seed = random_seed
        self.history = None
        self.mixed_precision_enabled = False
        
        # Create save directory if it doesn't exist
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Set random seeds for reproducibility
        np.random.seed(self.random_seed)
        tf.random.set_seed(self.random_seed)
        
        # Configure GPU memory growth
        if enable_gpu_memory_growth:
            configure_gpu_memory_growth()
        
        # Enable mixed precision training if requested
        if use_mixed_precision:
            self.mixed_precision_enabled = enable_mixed_precision()
        
        logger.info(f"TrainingManager initialized:")
        logger.info(f"  Save directory: {self.save_dir}")
        logger.info(f"  Random seed: {self.random_seed}")
        logger.info(f"  Mixed precision: {self.mixed_precision_enabled}")
        logger.info(f"  GPU memory growth: {enable_gpu_memory_growth}")
    
    def prepare_data_splits(self,
                           X: np.ndarray,
                           y: np.ndarray,
                           validation_split: float = 0.2,
                           stratify: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Create stratified train/validation splits with fixed random seed.
        
        Args:
            X: Input images array (N, H, W, C)
            y: Labels array (N,) with integer labels
            validation_split: Fraction of data to use for validation (default: 0.2)
            stratify: Whether to maintain class balance in splits (default: True)
        
        Returns:
            Tuple of (X_train, X_val, y_train, y_val)
        """
        logger.info(f"Creating data splits with validation_split={validation_split}")
        logger.info(f"Total samples: {len(X)}")
        
        # Perform stratified split to maintain class balance
        stratify_labels = y if stratify else None
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y,
            test_size=validation_split,
            random_state=self.random_seed,
            stratify=stratify_labels
        )
        
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Validation samples: {len(X_val)}")
        
        # Log class distribution
        if stratify:
            train_class_dist = np.bincount(y_train)
            val_class_dist = np.bincount(y_val)
            logger.info(f"Training class distribution: {train_class_dist}")
            logger.info(f"Validation class distribution: {val_class_dist}")
        
        # Convert labels to categorical (one-hot encoding) for softmax output
        y_train_cat = to_categorical(y_train, num_classes=2)
        y_val_cat = to_categorical(y_val, num_classes=2)
        
        logger.info(f"Labels converted to categorical format (one-hot encoding)")
        
        return X_train, X_val, y_train_cat, y_val_cat

    def setup_callbacks(self,
                       monitor: str = 'val_accuracy',
                       early_stopping_patience: int = 7,
                       reduce_lr_patience: int = 3,
                       tensorboard_log_dir: Optional[str] = None) -> List[Callback]:
        """
        Configure training callbacks for monitoring and optimization.
        
        Callbacks:
        - ModelCheckpoint: Save best model weights based on validation accuracy
        - EarlyStopping: Stop training if no improvement (patience=7 epochs)
        - ReduceLROnPlateau: Reduce learning rate on plateau (patience=3 epochs)
        - TensorBoard: Log training metrics for visualization
        
        Args:
            monitor: Metric to monitor (default: 'val_accuracy')
            early_stopping_patience: Epochs to wait before early stopping (default: 7)
            reduce_lr_patience: Epochs to wait before reducing LR (default: 3)
            tensorboard_log_dir: Directory for TensorBoard logs (default: save_dir/logs)
        
        Returns:
            List of configured callbacks
        """
        logger.info("Setting up training callbacks...")
        
        callbacks = []
        
        # ModelCheckpoint: Save best model weights
        checkpoint_path = self.save_dir / 'best_model.h5'
        checkpoint_callback = ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=monitor,
            mode='max',  # Maximize validation accuracy
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        )
        callbacks.append(checkpoint_callback)
        logger.info(f"  ✓ ModelCheckpoint: {checkpoint_path} (monitor={monitor})")
        
        # EarlyStopping: Stop if no improvement
        early_stopping_callback = EarlyStopping(
            monitor=monitor,
            mode='max',
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping_callback)
        logger.info(f"  ✓ EarlyStopping: patience={early_stopping_patience}")
        
        # ReduceLROnPlateau: Reduce learning rate on plateau
        reduce_lr_callback = ReduceLROnPlateau(
            monitor=monitor,
            mode='max',
            factor=0.5,  # Reduce LR by half
            patience=reduce_lr_patience,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr_callback)
        logger.info(f"  ✓ ReduceLROnPlateau: patience={reduce_lr_patience}, factor=0.5")
        
        # TensorBoard: Log training metrics
        if tensorboard_log_dir is None:
            tensorboard_log_dir = self.save_dir / 'logs'
        
        tensorboard_log_dir = Path(tensorboard_log_dir)
        tensorboard_log_dir.mkdir(parents=True, exist_ok=True)
        
        tensorboard_callback = TensorBoard(
            log_dir=str(tensorboard_log_dir),
            histogram_freq=0,
            write_graph=True,
            write_images=False,
            update_freq='epoch'
        )
        callbacks.append(tensorboard_callback)
        logger.info(f"  ✓ TensorBoard: {tensorboard_log_dir}")
        
        logger.info(f"Callbacks configured successfully!")
        
        return callbacks
    
    def train(self,
             train_data: Tuple[np.ndarray, np.ndarray],
             val_data: Tuple[np.ndarray, np.ndarray],
             epochs: int = 50,
             batch_size: int = 32,
             callbacks: Optional[List[Callback]] = None,
             verbose: int = 1) -> keras.callbacks.History:
        """
        Train model with validation monitoring.
        
        Args:
            train_data: Tuple of (X_train, y_train)
            val_data: Tuple of (X_val, y_val)
            epochs: Number of training epochs
            batch_size: Batch size for training
            callbacks: List of callbacks (if None, uses default callbacks)
            verbose: Verbosity mode (0=silent, 1=progress bar, 2=one line per epoch)
        
        Returns:
            Training history object
        """
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        logger.info("=" * 80)
        logger.info("Starting model training")
        logger.info("=" * 80)
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Validation samples: {len(X_val)}")
        logger.info(f"Epochs: {epochs}")
        logger.info(f"Batch size: {batch_size}")
        logger.info(f"Steps per epoch: {len(X_train) // batch_size}")
        logger.info("=" * 80)
        
        # Use default callbacks if none provided
        if callbacks is None:
            callbacks = self.setup_callbacks()
        
        # Train the model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        logger.info("=" * 80)
        logger.info("Training completed!")
        logger.info("=" * 80)
        
        # Log final metrics
        final_metrics = {key: values[-1] for key, values in self.history.history.items()}
        logger.info("Final metrics:")
        for metric, value in final_metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return self.history
    
    def evaluate(self, 
                test_data: Tuple[np.ndarray, np.ndarray],
                batch_size: int = 32) -> Dict[str, float]:
        """
        Evaluate model performance on test/validation data.
        
        Args:
            test_data: Tuple of (X_test, y_test)
            batch_size: Batch size for evaluation
        
        Returns:
            Dictionary of metrics (loss, accuracy, precision, recall)
        """
        X_test, y_test = test_data
        
        logger.info(f"Evaluating model on {len(X_test)} samples...")
        
        # Evaluate model
        results = self.model.evaluate(X_test, y_test, batch_size=batch_size, verbose=0)
        
        # Create metrics dictionary
        metrics = {}
        for i, metric_name in enumerate(self.model.metrics_names):
            metrics[metric_name] = results[i]
        
        logger.info("Evaluation results:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def save_model(self, filepath: Optional[str] = None):
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model (default: save_dir/final_model.h5)
        """
        if filepath is None:
            filepath = self.save_dir / 'final_model.h5'
        else:
            filepath = Path(filepath)
        
        self.model.save(str(filepath))
        logger.info(f"Model saved to {filepath}")
    
    def save_history(self, filepath: Optional[str] = None):
        """
        Save training history to file.
        
        Args:
            filepath: Path to save history (default: save_dir/training_history.npy)
        """
        if self.history is None:
            logger.warning("No training history to save")
            return
        
        if filepath is None:
            filepath = self.save_dir / 'training_history.npy'
        else:
            filepath = Path(filepath)
        
        np.save(str(filepath), self.history.history)
        logger.info(f"Training history saved to {filepath}")

    def train_two_phase(self,
                       train_data: Tuple[np.ndarray, np.ndarray],
                       val_data: Tuple[np.ndarray, np.ndarray],
                       phase1_epochs: int = 10,
                       phase2_epochs: int = 30,
                       batch_size: int = 32,
                       phase2_learning_rate: float = 0.00001,
                       num_layers_to_unfreeze: Optional[int] = None,
                       verbose: int = 1) -> Dict[str, keras.callbacks.History]:
        """
        Implement two-phase training strategy for transfer learning.
        
        Phase 1: Train classification head with frozen backbone (10 epochs)
        - Only the classification head layers are trainable
        - Allows the head to adapt to the new task
        
        Phase 2: Fine-tune top layers of backbone (20-40 epochs)
        - Unfreeze top layers of the backbone
        - Fine-tune with lower learning rate
        - Improves feature extraction for the specific task
        
        Args:
            train_data: Tuple of (X_train, y_train)
            val_data: Tuple of (X_val, y_val)
            phase1_epochs: Number of epochs for phase 1 (default: 10)
            phase2_epochs: Number of epochs for phase 2 (default: 30)
            batch_size: Batch size for training
            phase2_learning_rate: Lower learning rate for phase 2 (default: 0.00001)
            num_layers_to_unfreeze: Number of backbone layers to unfreeze in phase 2
                                   (None = unfreeze all, recommended: 20-50)
            verbose: Verbosity mode
        
        Returns:
            Dictionary with 'phase1' and 'phase2' training histories
        """
        logger.info("=" * 80)
        logger.info("TWO-PHASE TRAINING STRATEGY")
        logger.info("=" * 80)
        
        histories = {}
        
        # ========== PHASE 1: Train classification head with frozen backbone ==========
        logger.info("")
        logger.info("=" * 80)
        logger.info("PHASE 1: Training classification head (frozen backbone)")
        logger.info("=" * 80)
        logger.info(f"Epochs: {phase1_epochs}")
        logger.info(f"Backbone: FROZEN")
        logger.info("=" * 80)
        
        # Ensure backbone is frozen (should already be frozen from model building)
        trainable_count = sum([1 for layer in self.model.layers if layer.trainable])
        logger.info(f"Trainable layers: {trainable_count}")
        
        # Setup callbacks for phase 1
        phase1_checkpoint_path = self.save_dir / 'phase1_best_model.h5'
        phase1_callbacks = [
            ModelCheckpoint(
                filepath=str(phase1_checkpoint_path),
                monitor='val_accuracy',
                mode='max',
                save_best_only=True,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_accuracy',
                mode='max',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_accuracy',
                mode='max',
                factor=0.5,
                patience=2,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train phase 1
        phase1_history = self.train(
            train_data=train_data,
            val_data=val_data,
            epochs=phase1_epochs,
            batch_size=batch_size,
            callbacks=phase1_callbacks,
            verbose=verbose
        )
        histories['phase1'] = phase1_history
        
        # Save phase 1 checkpoint
        phase1_final_path = self.save_dir / 'phase1_final_model.h5'
        self.model.save(str(phase1_final_path))
        logger.info(f"Phase 1 model saved to {phase1_final_path}")
        
        # ========== PHASE 2: Fine-tune top layers of backbone ==========
        logger.info("")
        logger.info("=" * 80)
        logger.info("PHASE 2: Fine-tuning backbone layers")
        logger.info("=" * 80)
        logger.info(f"Epochs: {phase2_epochs}")
        logger.info(f"Learning rate: {phase2_learning_rate}")
        
        # Unfreeze backbone layers
        self._unfreeze_backbone_layers(num_layers=num_layers_to_unfreeze)
        
        # Recompile model with lower learning rate for fine-tuning
        logger.info(f"Recompiling model with learning_rate={phase2_learning_rate}...")
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=phase2_learning_rate),
            loss=keras.losses.CategoricalCrossentropy(),
            metrics=[
                keras.metrics.CategoricalAccuracy(name='accuracy'),
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')
            ]
        )
        logger.info("Model recompiled successfully!")
        
        trainable_count = sum([1 for layer in self.model.layers if layer.trainable])
        logger.info(f"Trainable layers after unfreezing: {trainable_count}")
        logger.info("=" * 80)
        
        # Setup callbacks for phase 2
        phase2_checkpoint_path = self.save_dir / 'phase2_best_model.h5'
        phase2_callbacks = [
            ModelCheckpoint(
                filepath=str(phase2_checkpoint_path),
                monitor='val_accuracy',
                mode='max',
                save_best_only=True,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_accuracy',
                mode='max',
                patience=7,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_accuracy',
                mode='max',
                factor=0.5,
                patience=3,
                min_lr=1e-8,
                verbose=1
            ),
            TensorBoard(
                log_dir=str(self.save_dir / 'logs' / 'phase2'),
                histogram_freq=0,
                write_graph=True
            )
        ]
        
        # Train phase 2
        phase2_history = self.train(
            train_data=train_data,
            val_data=val_data,
            epochs=phase2_epochs,
            batch_size=batch_size,
            callbacks=phase2_callbacks,
            verbose=verbose
        )
        histories['phase2'] = phase2_history
        
        # Save phase 2 checkpoint
        phase2_final_path = self.save_dir / 'phase2_final_model.h5'
        self.model.save(str(phase2_final_path))
        logger.info(f"Phase 2 model saved to {phase2_final_path}")
        
        # ========== Summary ==========
        logger.info("")
        logger.info("=" * 80)
        logger.info("TWO-PHASE TRAINING COMPLETED")
        logger.info("=" * 80)
        
        # Get best metrics from each phase
        phase1_best_val_acc = max(phase1_history.history['val_accuracy'])
        phase2_best_val_acc = max(phase2_history.history['val_accuracy'])
        
        logger.info(f"Phase 1 best validation accuracy: {phase1_best_val_acc:.4f}")
        logger.info(f"Phase 2 best validation accuracy: {phase2_best_val_acc:.4f}")
        logger.info(f"Improvement: {(phase2_best_val_acc - phase1_best_val_acc):.4f}")
        logger.info("=" * 80)
        
        return histories
    
    def _unfreeze_backbone_layers(self, num_layers: Optional[int] = None):
        """
        Unfreeze backbone layers for fine-tuning.
        
        This method identifies the backbone model within the full model and
        unfreezes its layers according to the specified strategy.
        
        Args:
            num_layers: Number of top layers to unfreeze (None = unfreeze all)
        """
        # Find the backbone model (it's typically one of the first layers)
        backbone = None
        for layer in self.model.layers:
            if hasattr(layer, 'layers') and len(layer.layers) > 10:
                # This is likely the backbone (has many layers)
                backbone = layer
                break
        
        if backbone is None:
            logger.warning("Could not identify backbone model, unfreezing all layers")
            for layer in self.model.layers:
                layer.trainable = True
            return
        
        logger.info(f"Found backbone: {backbone.name} with {len(backbone.layers)} layers")
        
        if num_layers is None:
            # Unfreeze all backbone layers
            for layer in backbone.layers:
                layer.trainable = True
            logger.info(f"Unfrozen all {len(backbone.layers)} backbone layers")
        else:
            # Unfreeze only the top num_layers
            total_layers = len(backbone.layers)
            layers_to_freeze = max(0, total_layers - num_layers)
            
            for i, layer in enumerate(backbone.layers):
                if i < layers_to_freeze:
                    layer.trainable = False
                else:
                    layer.trainable = True
            
            unfrozen_count = sum([1 for layer in backbone.layers if layer.trainable])
            logger.info(f"Unfrozen top {unfrozen_count} backbone layers (out of {total_layers})")


# Utility function for quick two-phase training
def train_model_two_phase(model: keras.Model,
                         X_train: np.ndarray,
                         y_train: np.ndarray,
                         X_val: np.ndarray,
                         y_val: np.ndarray,
                         phase1_epochs: int = 10,
                         phase2_epochs: int = 30,
                         batch_size: int = 32,
                         save_dir: str = './models') -> TrainingManager:
    """
    Utility function to quickly train a model using two-phase strategy.
    
    Args:
        model: Compiled Keras model
        X_train: Training images
        y_train: Training labels (categorical)
        X_val: Validation images
        y_val: Validation labels (categorical)
        phase1_epochs: Epochs for phase 1
        phase2_epochs: Epochs for phase 2
        batch_size: Batch size
        save_dir: Directory to save models
    
    Returns:
        TrainingManager instance with trained model
    """
    trainer = TrainingManager(model=model, save_dir=save_dir)
    
    trainer.train_two_phase(
        train_data=(X_train, y_train),
        val_data=(X_val, y_val),
        phase1_epochs=phase1_epochs,
        phase2_epochs=phase2_epochs,
        batch_size=batch_size
    )
    
    return trainer
