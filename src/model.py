"""
Model architecture module for deepfake detection system.
Implements DeepfakeClassifier with transfer learning support.
"""

import logging
import os
from pathlib import Path
from typing import Tuple, Optional
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import (
    EfficientNetB0,
    ResNet50,
    MobileNetV2
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.metrics import (
    CategoricalAccuracy,
    Precision,
    Recall
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def setup_model_weight_caching():
    """
    Configure TensorFlow to cache downloaded model weights to avoid re-downloads.
    Sets up the Keras cache directory for pre-trained model weights.
    """
    # Get Keras cache directory
    cache_dir = Path.home() / '.keras'
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Set environment variable for Keras cache
    os.environ['KERAS_HOME'] = str(cache_dir)
    
    logger.info(f"✓ Model weight caching configured")
    logger.info(f"  Cache directory: {cache_dir}")
    
    return cache_dir


class DeepfakeClassifier:
    """
    DeepfakeClassifier class for building and configuring the model architecture.
    
    Supports multiple pre-trained backbones (EfficientNetB0, ResNet50, MobileNetV2)
    with transfer learning and fine-tuning capabilities.
    """
    
    SUPPORTED_BACKBONES = ['efficientnet', 'resnet50', 'mobilenet']
    
    def __init__(self, 
                 backbone: str = 'efficientnet',
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = 2,
                 dropout_rate: float = 0.3,
                 use_gradient_checkpointing: bool = False):
        """
        Initialize DeepfakeClassifier with specified backbone and configuration.
        
        Args:
            backbone: Backbone architecture ('efficientnet', 'resnet50', or 'mobilenet')
            input_shape: Input image shape (height, width, channels)
            num_classes: Number of output classes (2 for binary classification)
            dropout_rate: Dropout rate for regularization (0.3-0.5 recommended)
            use_gradient_checkpointing: Enable gradient checkpointing to reduce memory usage
                                       (trades computation for memory, useful for large models)
        
        Raises:
            ValueError: If backbone is not supported
        """
        if backbone.lower() not in self.SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{backbone}'. "
                f"Supported backbones: {self.SUPPORTED_BACKBONES}"
            )
        
        self.backbone_name = backbone.lower()
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.model = None
        self.backbone_model = None
        
        # Setup model weight caching
        setup_model_weight_caching()
        
        logger.info(f"DeepfakeClassifier initialized:")
        logger.info(f"  Backbone: {self.backbone_name}")
        logger.info(f"  Input shape: {self.input_shape}")
        logger.info(f"  Number of classes: {self.num_classes}")
        logger.info(f"  Dropout rate: {self.dropout_rate}")
        logger.info(f"  Gradient checkpointing: {self.use_gradient_checkpointing}")
    
    def build_model(self, freeze_backbone: bool = True) -> Model:
        """
        Build complete model architecture with pre-trained backbone and classification head.
        
        Architecture:
        - Pre-trained CNN backbone (EfficientNetB0/ResNet50/MobileNetV2)
        - Global Average Pooling layer
        - Dense layer (256 units, ReLU activation)
        - Dropout layer (rate 0.3-0.5)
        - Output layer (2 units, Softmax activation)
        
        Args:
            freeze_backbone: Whether to freeze backbone layers for transfer learning
        
        Returns:
            Compiled Keras model
        """
        logger.info("Building model architecture...")
        
        # Load pre-trained backbone
        self.backbone_model = self._load_backbone()
        
        # Freeze backbone layers if requested
        if freeze_backbone:
            self._freeze_backbone()
            logger.info(f"Backbone layers frozen for transfer learning")
        else:
            logger.info(f"Backbone layers unfrozen for fine-tuning")
        
        # Build classification head
        x = self.backbone_model.output
        
        # Global Average Pooling
        x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
        
        # Dense layer with ReLU activation
        x = layers.Dense(256, activation='relu', name='dense_256')(x)
        
        # Dropout for regularization
        x = layers.Dropout(self.dropout_rate, name=f'dropout_{self.dropout_rate}')(x)
        
        # Output layer with Softmax activation
        outputs = layers.Dense(
            self.num_classes, 
            activation='softmax', 
            name='output_softmax'
        )(x)
        
        # Create complete model
        self.model = Model(
            inputs=self.backbone_model.input,
            outputs=outputs,
            name=f'deepfake_classifier_{self.backbone_name}'
        )
        
        # Log model summary
        logger.info(f"Model built successfully!")
        logger.info(f"Total parameters: {self.model.count_params():,}")
        trainable_params = sum([tf.size(w).numpy() for w in self.model.trainable_weights])
        logger.info(f"Trainable parameters: {trainable_params:,}")
        
        return self.model
    
    def _load_backbone(self) -> Model:
        """
        Load pre-trained backbone model with ImageNet weights.
        
        Returns:
            Pre-trained backbone model
        """
        logger.info(f"Loading {self.backbone_name} backbone with ImageNet weights...")
        
        if self.backbone_name == 'efficientnet':
            backbone = EfficientNetB0(
                include_top=False,
                weights='imagenet',
                input_shape=self.input_shape,
                pooling=None
            )
            logger.info("EfficientNetB0 loaded (5.3M parameters)")
        
        elif self.backbone_name == 'resnet50':
            backbone = ResNet50(
                include_top=False,
                weights='imagenet',
                input_shape=self.input_shape,
                pooling=None
            )
            logger.info("ResNet50 loaded (25.6M parameters)")
        
        elif self.backbone_name == 'mobilenet':
            backbone = MobileNetV2(
                include_top=False,
                weights='imagenet',
                input_shape=self.input_shape,
                pooling=None,
                alpha=1.0
            )
            logger.info("MobileNetV2 loaded (3.5M parameters)")
        
        return backbone
    
    def _freeze_backbone(self):
        """
        Freeze all layers in the backbone model for transfer learning.
        """
        if self.backbone_model is None:
            raise ValueError("Backbone model not loaded. Call build_model() first.")
        
        for layer in self.backbone_model.layers:
            layer.trainable = False
        
        frozen_count = len(self.backbone_model.layers)
        logger.info(f"Frozen {frozen_count} backbone layers")
    
    def unfreeze_backbone(self, num_layers: Optional[int] = None):
        """
        Unfreeze backbone layers for fine-tuning.
        
        Args:
            num_layers: Number of top layers to unfreeze. If None, unfreezes all layers.
                       For gradual fine-tuning, start with fewer layers (e.g., 20-50).
        """
        if self.backbone_model is None:
            raise ValueError("Backbone model not loaded. Call build_model() first.")
        
        if num_layers is None:
            # Unfreeze all layers
            for layer in self.backbone_model.layers:
                layer.trainable = True
            logger.info(f"Unfrozen all {len(self.backbone_model.layers)} backbone layers")
        else:
            # Unfreeze only the top num_layers
            total_layers = len(self.backbone_model.layers)
            layers_to_freeze = max(0, total_layers - num_layers)
            
            for i, layer in enumerate(self.backbone_model.layers):
                if i < layers_to_freeze:
                    layer.trainable = False
                else:
                    layer.trainable = True
            
            unfrozen_count = sum([1 for layer in self.backbone_model.layers if layer.trainable])
            logger.info(f"Unfrozen top {unfrozen_count} backbone layers (out of {total_layers})")
        
        # Recompile model after unfreezing
        if self.model is not None:
            logger.info("Model needs to be recompiled after unfreezing layers")
    
    def compile_model(self, learning_rate: float = 0.0001):
        """
        Compile model with optimizer, loss function, and metrics.
        
        Configuration:
        - Optimizer: Adam with configurable learning rate
        - Loss: Categorical cross-entropy (for 2-class softmax output)
        - Metrics: Accuracy, Precision, Recall
        
        For mixed precision training, loss scaling is automatically applied.
        
        Args:
            learning_rate: Learning rate for Adam optimizer (0.0001-0.001 recommended)
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        logger.info(f"Compiling model with learning_rate={learning_rate}...")
        
        # Adam optimizer
        optimizer = Adam(learning_rate=learning_rate)
        
        # Wrap optimizer with loss scaling for mixed precision training
        # This is automatically handled by TensorFlow when mixed precision is enabled
        current_policy = tf.keras.mixed_precision.global_policy()
        if current_policy.name == 'mixed_float16':
            # Loss scaling is automatically applied for mixed precision
            logger.info("  Using automatic loss scaling for mixed precision training")
        
        # Categorical cross-entropy loss (for softmax output)
        loss = CategoricalCrossentropy()
        
        # Metrics: accuracy, precision, recall
        metrics = [
            CategoricalAccuracy(name='accuracy'),
            Precision(name='precision'),
            Recall(name='recall')
        ]
        
        # Compile model
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        logger.info("Model compiled successfully!")
        logger.info(f"  Optimizer: Adam (lr={learning_rate})")
        logger.info(f"  Loss: Categorical Cross-Entropy")
        logger.info(f"  Metrics: Accuracy, Precision, Recall")
        logger.info(f"  Precision policy: {current_policy.name}")
    
    def get_model(self) -> Model:
        """
        Get the compiled model.
        
        Returns:
            Compiled Keras model
        
        Raises:
            ValueError: If model hasn't been built yet
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        return self.model
    
    def get_feature_extractor(self) -> Model:
        """
        Get the backbone model for feature extraction.
        
        Returns:
            Backbone model (without classification head)
        
        Raises:
            ValueError: If backbone hasn't been loaded yet
        """
        if self.backbone_model is None:
            raise ValueError("Backbone not loaded. Call build_model() first.")
        return self.backbone_model
    
    def summary(self):
        """
        Print model summary.
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        self.model.summary()
    
    def save_model(self, filepath: str):
        """
        Save the complete model to disk.
        
        Args:
            filepath: Path to save the model (e.g., 'models/best_model.h5')
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a saved model from disk.
        
        Args:
            filepath: Path to the saved model file
        """
        self.model = keras.models.load_model(filepath)
        logger.info(f"Model loaded from {filepath}")
    
    def get_trainable_params_count(self) -> Tuple[int, int]:
        """
        Get count of trainable and non-trainable parameters.
        
        Returns:
            Tuple of (trainable_params, non_trainable_params)
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        trainable = sum([tf.size(w).numpy() for w in self.model.trainable_weights])
        non_trainable = sum([tf.size(w).numpy() for w in self.model.non_trainable_weights])
        
        return trainable, non_trainable


# Utility function for quick model creation
def create_deepfake_classifier(backbone: str = 'efficientnet',
                               input_shape: Tuple[int, int, int] = (224, 224, 3),
                               learning_rate: float = 0.0001,
                               dropout_rate: float = 0.3,
                               freeze_backbone: bool = True,
                               use_gradient_checkpointing: bool = False) -> Model:
    """
    Utility function to quickly create and compile a deepfake classifier.
    
    Args:
        backbone: Backbone architecture ('efficientnet', 'resnet50', or 'mobilenet')
        input_shape: Input image shape
        learning_rate: Learning rate for optimizer
        dropout_rate: Dropout rate for regularization
        freeze_backbone: Whether to freeze backbone layers
        use_gradient_checkpointing: Enable gradient checkpointing for memory efficiency
    
    Returns:
        Compiled Keras model ready for training
    """
    classifier = DeepfakeClassifier(
        backbone=backbone,
        input_shape=input_shape,
        dropout_rate=dropout_rate,
        use_gradient_checkpointing=use_gradient_checkpointing
    )
    
    classifier.build_model(freeze_backbone=freeze_backbone)
    classifier.compile_model(learning_rate=learning_rate)
    
    return classifier.get_model()
