"""
Performance optimization configuration module.
Provides utilities to configure and manage performance optimizations.
"""

import logging
from dataclasses import dataclass
from typing import Optional

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class PerformanceConfig:
    """
    Configuration for performance optimizations.
    
    Attributes:
        use_mixed_precision: Enable mixed precision training (float16) for faster computation
        enable_gpu_memory_growth: Enable GPU memory growth to prevent OOM errors
        use_gradient_checkpointing: Enable gradient checkpointing for memory efficiency
        inference_batch_size: Batch size for inference (32-64 recommended)
        training_batch_size: Batch size for training
        use_data_caching: Cache preprocessed images in memory
        cache_size_mb: Maximum cache size in megabytes
        parallel_image_loading: Use parallel workers for image loading
        num_loading_workers: Number of parallel workers for image loading
        prefetch_data: Enable data prefetching in tf.data pipeline
    """
    # Computational efficiency
    use_mixed_precision: bool = True
    enable_gpu_memory_growth: bool = True
    use_gradient_checkpointing: bool = False
    
    # Batch processing
    inference_batch_size: int = 64
    training_batch_size: int = 32
    
    # Data pipeline optimization
    use_data_caching: bool = False
    cache_size_mb: int = 512
    parallel_image_loading: bool = True
    num_loading_workers: int = 4
    prefetch_data: bool = True
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.inference_batch_size < 1:
            raise ValueError("inference_batch_size must be >= 1")
        if self.training_batch_size < 1:
            raise ValueError("training_batch_size must be >= 1")
        if self.cache_size_mb < 0:
            raise ValueError("cache_size_mb must be >= 0")
        if self.num_loading_workers < 1:
            raise ValueError("num_loading_workers must be >= 1")
    
    def log_config(self):
        """Log the current performance configuration."""
        logger.info("=" * 60)
        logger.info("PERFORMANCE CONFIGURATION")
        logger.info("=" * 60)
        logger.info("Computational Efficiency:")
        logger.info(f"  Mixed precision training: {self.use_mixed_precision}")
        logger.info(f"  GPU memory growth: {self.enable_gpu_memory_growth}")
        logger.info(f"  Gradient checkpointing: {self.use_gradient_checkpointing}")
        logger.info("")
        logger.info("Batch Processing:")
        logger.info(f"  Inference batch size: {self.inference_batch_size}")
        logger.info(f"  Training batch size: {self.training_batch_size}")
        logger.info("")
        logger.info("Data Pipeline:")
        logger.info(f"  Data caching: {self.use_data_caching}")
        if self.use_data_caching:
            logger.info(f"  Cache size: {self.cache_size_mb} MB")
        logger.info(f"  Parallel image loading: {self.parallel_image_loading}")
        if self.parallel_image_loading:
            logger.info(f"  Loading workers: {self.num_loading_workers}")
        logger.info(f"  Data prefetching: {self.prefetch_data}")
        logger.info("=" * 60)


# Predefined configurations for different scenarios

def get_default_config() -> PerformanceConfig:
    """
    Get default performance configuration.
    Balanced settings for most use cases.
    """
    return PerformanceConfig()


def get_high_performance_config() -> PerformanceConfig:
    """
    Get high-performance configuration.
    Optimized for speed with higher memory usage.
    """
    return PerformanceConfig(
        use_mixed_precision=True,
        enable_gpu_memory_growth=True,
        use_gradient_checkpointing=False,
        inference_batch_size=64,
        training_batch_size=32,
        use_data_caching=True,
        cache_size_mb=1024,
        parallel_image_loading=True,
        num_loading_workers=8,
        prefetch_data=True
    )


def get_memory_efficient_config() -> PerformanceConfig:
    """
    Get memory-efficient configuration.
    Optimized for low memory usage with slower speed.
    """
    return PerformanceConfig(
        use_mixed_precision=True,
        enable_gpu_memory_growth=True,
        use_gradient_checkpointing=True,
        inference_batch_size=16,
        training_batch_size=16,
        use_data_caching=False,
        cache_size_mb=256,
        parallel_image_loading=True,
        num_loading_workers=2,
        prefetch_data=True
    )


def get_cpu_config() -> PerformanceConfig:
    """
    Get CPU-optimized configuration.
    Optimized for CPU-only training/inference.
    """
    return PerformanceConfig(
        use_mixed_precision=False,  # Mixed precision not beneficial on CPU
        enable_gpu_memory_growth=False,
        use_gradient_checkpointing=False,
        inference_batch_size=32,
        training_batch_size=16,
        use_data_caching=True,
        cache_size_mb=512,
        parallel_image_loading=True,
        num_loading_workers=4,
        prefetch_data=True
    )


def apply_performance_config(config: PerformanceConfig):
    """
    Apply performance configuration to the system.
    
    This function configures TensorFlow and other components based on
    the provided performance configuration.
    
    Args:
        config: PerformanceConfig instance
    """
    import tensorflow as tf
    from src.trainer import configure_gpu_memory_growth, enable_mixed_precision
    
    logger.info("Applying performance configuration...")
    
    # Configure GPU memory growth
    if config.enable_gpu_memory_growth:
        configure_gpu_memory_growth()
    
    # Enable mixed precision
    if config.use_mixed_precision:
        enable_mixed_precision()
    
    # Log configuration
    config.log_config()
    
    logger.info("Performance configuration applied successfully!")


# Example usage
if __name__ == "__main__":
    # Default configuration
    config = get_default_config()
    config.log_config()
    
    print("\n")
    
    # High performance configuration
    hp_config = get_high_performance_config()
    hp_config.log_config()
    
    print("\n")
    
    # Memory efficient configuration
    mem_config = get_memory_efficient_config()
    mem_config.log_config()
    
    print("\n")
    
    # CPU configuration
    cpu_config = get_cpu_config()
    cpu_config.log_config()
