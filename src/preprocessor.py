"""
Image preprocessing module for deepfake detection system.
Handles image transformations, normalization, and data augmentation.
"""

import logging
from typing import Tuple, Optional, List, Dict
import numpy as np
from PIL import Image, ImageEnhance
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PreprocessedImageCache:
    """
    Cache for preprocessed images to avoid redundant preprocessing.
    Useful when the same images are processed multiple times.
    """
    
    def __init__(self, max_size_mb: int = 1024):
        """
        Initialize cache with maximum size limit.
        
        Args:
            max_size_mb: Maximum cache size in megabytes (default: 1024 MB = 1 GB)
        """
        self.cache: Dict[str, np.ndarray] = {}
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self.current_size_bytes = 0
        logger.info(f"Preprocessed image cache initialized (max size: {max_size_mb} MB)")
    
    def get(self, key: str) -> Optional[np.ndarray]:
        """Get cached preprocessed image."""
        return self.cache.get(key)
    
    def put(self, key: str, image: np.ndarray):
        """
        Add preprocessed image to cache.
        
        Args:
            key: Cache key (e.g., file path)
            image: Preprocessed image array
        """
        # Calculate image size in bytes
        image_size = image.nbytes
        
        # Check if adding this image would exceed cache size
        if self.current_size_bytes + image_size > self.max_size_bytes:
            logger.debug(f"Cache full, not caching image (current: {self.current_size_bytes / 1024 / 1024:.2f} MB)")
            return
        
        self.cache[key] = image
        self.current_size_bytes += image_size
    
    def clear(self):
        """Clear all cached images."""
        self.cache.clear()
        self.current_size_bytes = 0
        logger.info("Preprocessed image cache cleared")
    
    def get_stats(self) -> Dict[str, any]:
        """Get cache statistics."""
        return {
            'num_images': len(self.cache),
            'size_mb': self.current_size_bytes / 1024 / 1024,
            'max_size_mb': self.max_size_bytes / 1024 / 1024
        }


class ImagePreprocessor:
    """
    ImagePreprocessor class for image transformations and augmentation.
    
    Handles resizing, normalization, and data augmentation for training,
    validation, and test datasets.
    """
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224), augment: bool = False,
                 use_cache: bool = False, cache_size_mb: int = 512):
        """
        Initialize ImagePreprocessor with target dimensions and augmentation flag.
        
        Args:
            target_size: Target image dimensions (height, width) for resizing
            augment: Whether to apply data augmentation (True for training, False for validation/test)
            use_cache: Whether to cache preprocessed images in memory (useful for validation/test sets)
            cache_size_mb: Maximum cache size in megabytes (default: 512 MB)
        """
        self.target_size = target_size
        self.augment = augment
        self.use_cache = use_cache
        
        # Initialize cache if requested
        if self.use_cache:
            self.cache = PreprocessedImageCache(max_size_mb=cache_size_mb)
        else:
            self.cache = None
        
        logger.info(f"ImagePreprocessor initialized with target_size={target_size}, augment={augment}, cache={use_cache}")
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Resize, normalize, and optionally augment a single image.
        
        Args:
            image: Input image as numpy array (H, W, C)
            
        Returns:
            Preprocessed image tensor (target_height, target_width, 3)
        """
        # Convert numpy array to PIL Image if needed
        if isinstance(image, np.ndarray):
            img = Image.fromarray(image.astype('uint8'))
        else:
            img = image
        
        # Resize to target size
        img = img.resize(self.target_size, Image.BILINEAR)
        
        # Apply augmentation if enabled
        if self.augment:
            img = self._apply_augmentation(img)
        
        # Convert back to numpy array
        img_array = np.array(img)
        
        # Normalize pixel values to 0-1 range
        img_array = img_array.astype('float32') / 255.0
        
        return img_array
    
    def _apply_augmentation(self, img: Image.Image) -> Image.Image:
        """
        Apply data augmentation transformations to an image.
        
        Augmentations applied:
        - Random horizontal flip (50% probability)
        - Random rotation (±15 degrees)
        - Random brightness adjustment (±20%)
        - Random contrast adjustment (±20%)
        - Random zoom (0.9-1.1x scale)
        
        Args:
            img: PIL Image
            
        Returns:
            Augmented PIL Image
        """
        # Random horizontal flip (50% probability)
        if np.random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        
        # Random rotation (±15 degrees)
        angle = np.random.uniform(-15, 15)
        img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(128, 128, 128))
        
        # Random brightness adjustment (±20%)
        brightness_factor = np.random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(brightness_factor)
        
        # Random contrast adjustment (±20%)
        contrast_factor = np.random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(contrast_factor)
        
        # Random zoom (0.9-1.1x scale)
        zoom_factor = np.random.uniform(0.9, 1.1)
        width, height = img.size
        new_width = int(width * zoom_factor)
        new_height = int(height * zoom_factor)
        
        # Resize with zoom
        img_zoomed = img.resize((new_width, new_height), Image.BILINEAR)
        
        # Crop or pad to original size
        if zoom_factor > 1.0:
            # Crop center
            left = (new_width - width) // 2
            top = (new_height - height) // 2
            img = img_zoomed.crop((left, top, left + width, top + height))
        else:
            # Pad to original size
            new_img = Image.new('RGB', (width, height), (128, 128, 128))
            left = (width - new_width) // 2
            top = (height - new_height) // 2
            new_img.paste(img_zoomed, (left, top))
            img = new_img
        
        return img
    
    def preprocess_batch(self, images: List[np.ndarray], image_keys: Optional[List[str]] = None) -> np.ndarray:
        """
        Preprocess a batch of images with optional caching.
        
        Args:
            images: List of image arrays
            image_keys: Optional list of cache keys (e.g., file paths) for caching
            
        Returns:
            Batch of preprocessed images as numpy array (batch_size, height, width, 3)
        """
        preprocessed = []
        
        for i, img in enumerate(images):
            # Try to get from cache if available
            cache_key = image_keys[i] if image_keys and i < len(image_keys) else None
            
            if self.use_cache and cache_key and self.cache:
                cached_img = self.cache.get(cache_key)
                if cached_img is not None:
                    preprocessed.append(cached_img)
                    continue
            
            # Preprocess image
            processed_img = self.preprocess_image(img)
            preprocessed.append(processed_img)
            
            # Cache if enabled
            if self.use_cache and cache_key and self.cache:
                self.cache.put(cache_key, processed_img)
        
        return np.array(preprocessed)
    
    def get_cache_stats(self) -> Optional[Dict[str, any]]:
        """
        Get cache statistics if caching is enabled.
        
        Returns:
            Dictionary with cache statistics or None if caching is disabled
        """
        if self.cache:
            return self.cache.get_stats()
        return None
    
    def clear_cache(self):
        """Clear the preprocessed image cache."""
        if self.cache:
            self.cache.clear()
    
    def create_data_generators(self, 
                               X_train: np.ndarray, 
                               y_train: np.ndarray, 
                               X_val: np.ndarray, 
                               y_val: np.ndarray,
                               batch_size: int = 32) -> Tuple[tf.keras.utils.Sequence, tf.keras.utils.Sequence]:
        """
        Create training and validation data generators with efficient batch processing.
        
        Args:
            X_train: Training images (already preprocessed)
            y_train: Training labels
            X_val: Validation images (already preprocessed)
            y_val: Validation labels
            batch_size: Batch size for generators
            
        Returns:
            Tuple of (train_generator, val_generator)
        """
        logger.info(f"Creating data generators with batch_size={batch_size}")
        logger.info(f"Training set: {len(X_train)} samples")
        logger.info(f"Validation set: {len(X_val)} samples")
        
        # Create training generator with augmentation
        train_generator = DataGenerator(
            X_train, y_train, 
            batch_size=batch_size, 
            augment=True,
            shuffle=True,
            target_size=self.target_size
        )
        
        # Create validation generator without augmentation
        val_generator = DataGenerator(
            X_val, y_val,
            batch_size=batch_size,
            augment=False,
            shuffle=False,
            target_size=self.target_size
        )
        
        return train_generator, val_generator


class DataGenerator(tf.keras.utils.Sequence):
    """
    Custom data generator for efficient batch processing with optional augmentation.
    
    Implements tf.keras.utils.Sequence for efficient data loading with prefetching
    and parallel processing support.
    """
    
    def __init__(self, 
                 images: np.ndarray, 
                 labels: np.ndarray,
                 batch_size: int = 32,
                 augment: bool = False,
                 shuffle: bool = True,
                 target_size: Tuple[int, int] = (224, 224)):
        """
        Initialize data generator.
        
        Args:
            images: Array of images (already preprocessed and normalized)
            labels: Array of labels
            batch_size: Batch size
            augment: Whether to apply data augmentation
            shuffle: Whether to shuffle data at end of each epoch
            target_size: Target image size (for augmentation reference)
        """
        self.images = images
        self.labels = labels
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.target_size = target_size
        self.indices = np.arange(len(self.images))
        
        if self.shuffle:
            np.random.shuffle(self.indices)
        
        # Create augmentation generator if needed
        if self.augment:
            self.aug_generator = ImageDataGenerator(
                rotation_range=15,
                width_shift_range=0.1,
                height_shift_range=0.1,
                horizontal_flip=True,
                brightness_range=[0.8, 1.2],
                zoom_range=[0.9, 1.1],
                fill_mode='constant',
                cval=0.5  # Fill with gray
            )
        else:
            self.aug_generator = None
    
    def __len__(self):
        """Return number of batches per epoch."""
        return int(np.ceil(len(self.images) / self.batch_size))
    
    def __getitem__(self, index):
        """
        Generate one batch of data.
        
        Args:
            index: Batch index
            
        Returns:
            Tuple of (batch_images, batch_labels)
        """
        # Get batch indices
        start_idx = index * self.batch_size
        end_idx = min((index + 1) * self.batch_size, len(self.images))
        batch_indices = self.indices[start_idx:end_idx]
        
        # Get batch data
        batch_images = self.images[batch_indices]
        batch_labels = self.labels[batch_indices]
        
        # Apply augmentation if enabled
        if self.augment and self.aug_generator is not None:
            augmented_images = []
            for img in batch_images:
                # Apply random augmentation
                img_aug = self.aug_generator.random_transform(img)
                augmented_images.append(img_aug)
            batch_images = np.array(augmented_images)
        
        return batch_images, batch_labels
    
    def on_epoch_end(self):
        """Shuffle indices at the end of each epoch if shuffle is enabled."""
        if self.shuffle:
            np.random.shuffle(self.indices)


def create_tf_dataset(images: np.ndarray,
                     labels: np.ndarray,
                     batch_size: int = 32,
                     augment: bool = False,
                     shuffle: bool = True,
                     prefetch: bool = True,
                     cache: bool = False) -> tf.data.Dataset:
    """
    Create a TensorFlow Dataset with efficient prefetching and parallel processing.
    
    This is an alternative to the DataGenerator class that uses tf.data API
    for potentially better performance with optimized data pipeline.
    
    Performance optimizations:
    - Parallel data loading with AUTOTUNE
    - Prefetching to overlap data loading and model execution
    - Optional caching to store preprocessed data in memory
    - Efficient batching and shuffling
    
    Args:
        images: Array of preprocessed images
        labels: Array of labels
        batch_size: Batch size
        augment: Whether to apply augmentation
        shuffle: Whether to shuffle data
        prefetch: Whether to enable prefetching (recommended: True)
        cache: Whether to cache preprocessed data in memory (use if dataset fits in RAM)
        
    Returns:
        tf.data.Dataset configured for training or validation
    """
    # Create dataset from tensors
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    
    # Cache dataset in memory if requested (before augmentation)
    # This is beneficial when dataset fits in memory and avoids repeated preprocessing
    if cache:
        dataset = dataset.cache()
        logger.info("Dataset caching enabled - preprocessed images will be stored in memory")
    
    # Shuffle if requested (use larger buffer for better randomization)
    if shuffle:
        buffer_size = min(len(images), 10000)  # Cap buffer size to avoid excessive memory usage
        dataset = dataset.shuffle(buffer_size=buffer_size)
    
    # Apply augmentation if requested with parallel processing
    if augment:
        def augment_fn(image, label):
            # Random horizontal flip
            image = tf.image.random_flip_left_right(image)
            
            # Random brightness
            image = tf.image.random_brightness(image, max_delta=0.2)
            
            # Random contrast
            image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
            
            # Ensure values stay in [0, 1] range
            image = tf.clip_by_value(image, 0.0, 1.0)
            
            return image, label
        
        # Use AUTOTUNE for parallel processing of augmentation
        dataset = dataset.map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Batch the data
    dataset = dataset.batch(batch_size)
    
    # Prefetch for performance - overlaps data loading with model execution
    # AUTOTUNE automatically determines optimal prefetch buffer size
    if prefetch:
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


# Utility functions for preprocessing

def resize_and_normalize(image: np.ndarray, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Simple utility to resize and normalize a single image.
    
    Args:
        image: Input image array
        target_size: Target dimensions
        
    Returns:
        Resized and normalized image
    """
    img = Image.fromarray(image.astype('uint8'))
    img = img.resize(target_size, Image.BILINEAR)
    img_array = np.array(img).astype('float32') / 255.0
    return img_array


def preprocess_dataset(images: List[np.ndarray], 
                       target_size: Tuple[int, int] = (224, 224),
                       augment: bool = False,
                       use_cache: bool = False,
                       batch_size: int = 100) -> np.ndarray:
    """
    Preprocess a complete dataset of images with optimized batch processing.
    
    Args:
        images: List of image arrays
        target_size: Target dimensions
        augment: Whether to apply augmentation
        use_cache: Whether to enable caching (useful for validation/test sets)
        batch_size: Batch size for progress logging
        
    Returns:
        Array of preprocessed images
    """
    preprocessor = ImagePreprocessor(target_size=target_size, augment=augment, use_cache=use_cache)
    preprocessed = []
    
    logger.info(f"Preprocessing {len(images)} images...")
    logger.info(f"  Target size: {target_size}")
    logger.info(f"  Augmentation: {augment}")
    logger.info(f"  Caching: {use_cache}")
    
    for i, img in enumerate(images):
        preprocessed.append(preprocessor.preprocess_image(img))
        
        if (i + 1) % batch_size == 0:
            logger.info(f"  Preprocessed {i + 1}/{len(images)} images")
    
    logger.info(f"Preprocessing complete!")
    
    # Log cache stats if caching was enabled
    if use_cache:
        cache_stats = preprocessor.get_cache_stats()
        if cache_stats:
            logger.info(f"Cache statistics: {cache_stats['num_images']} images, "
                       f"{cache_stats['size_mb']:.2f} MB used")
    
    return np.array(preprocessed)
