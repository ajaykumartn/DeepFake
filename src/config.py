"""
Configuration system for hyperparameter management.

This module provides a comprehensive configuration system for managing
hyperparameters, supporting dataclass definitions, command-line arguments,
and configuration file loading (JSON/YAML).
"""

import argparse
import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Dict, Any, List
import sys

# Try to import yaml, but make it optional
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    logging.warning("PyYAML not installed. YAML config file support disabled.")

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """
    Configuration dataclass for all training hyperparameters.
    
    This dataclass centralizes all hyperparameters used during training,
    making it easy to manage, validate, and serialize configurations.
    """
    
    # Data configuration
    data_dir: str = 'DATASET'
    validation_split: float = 0.2
    random_seed: int = 42
    
    # Model architecture
    backbone: str = 'efficientnet'  # 'efficientnet', 'resnet50', 'mobilenet'
    input_size: int = 224  # Image size (will be input_size x input_size)
    num_classes: int = 2
    dropout_rate: float = 0.3
    
    # Training hyperparameters
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 0.0001
    
    # Two-phase training
    use_two_phase: bool = False
    phase1_epochs: int = 10
    phase2_epochs: int = 30
    phase2_learning_rate: float = 0.00001
    num_layers_to_unfreeze: Optional[int] = 50
    
    # Callbacks configuration
    early_stopping_patience: int = 7
    reduce_lr_patience: int = 3
    reduce_lr_factor: float = 0.5
    min_learning_rate: float = 1e-7
    
    # Data augmentation
    use_augmentation: bool = True
    augmentation_config: Dict[str, Any] = field(default_factory=lambda: {
        'horizontal_flip': True,
        'rotation_range': 15,
        'brightness_range': (0.8, 1.2),
        'zoom_range': (0.9, 1.1),
        'width_shift_range': 0.1,
        'height_shift_range': 0.1
    })
    
    # Output configuration
    model_dir: str = 'models'
    log_dir: str = 'logs'
    save_best_only: bool = True
    
    # Performance optimization
    use_mixed_precision: bool = False
    prefetch_buffer_size: int = 2
    num_parallel_calls: int = 4
    
    # Experiment tracking
    experiment_name: Optional[str] = None
    notes: Optional[str] = None
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        self.validate()
    
    def validate(self):
        """
        Validate hyperparameter ranges and constraints.
        
        Raises:
            ValueError: If any hyperparameter is out of valid range
        """
        errors = []
        
        # Validate backbone
        valid_backbones = ['efficientnet', 'resnet50', 'mobilenet']
        if self.backbone.lower() not in valid_backbones:
            errors.append(f"backbone must be one of {valid_backbones}, got '{self.backbone}'")
        
        # Validate validation_split
        if not 0.0 < self.validation_split < 1.0:
            errors.append(f"validation_split must be between 0 and 1, got {self.validation_split}")
        
        # Validate batch_size
        if self.batch_size < 1:
            errors.append(f"batch_size must be positive, got {self.batch_size}")
        
        # Validate epochs
        if self.epochs < 1:
            errors.append(f"epochs must be positive, got {self.epochs}")
        
        # Validate learning_rate
        if not 0.0 < self.learning_rate < 1.0:
            errors.append(f"learning_rate must be between 0 and 1, got {self.learning_rate}")
        
        # Validate dropout_rate
        if not 0.0 <= self.dropout_rate < 1.0:
            errors.append(f"dropout_rate must be between 0 and 1, got {self.dropout_rate}")
        
        # Validate input_size
        if self.input_size < 32 or self.input_size > 512:
            errors.append(f"input_size must be between 32 and 512, got {self.input_size}")
        
        # Validate two-phase training parameters
        if self.use_two_phase:
            if self.phase1_epochs < 1:
                errors.append(f"phase1_epochs must be positive, got {self.phase1_epochs}")
            if self.phase2_epochs < 1:
                errors.append(f"phase2_epochs must be positive, got {self.phase2_epochs}")
            if not 0.0 < self.phase2_learning_rate < 1.0:
                errors.append(f"phase2_learning_rate must be between 0 and 1, got {self.phase2_learning_rate}")
        
        # Validate callback parameters
        if self.early_stopping_patience < 1:
            errors.append(f"early_stopping_patience must be positive, got {self.early_stopping_patience}")
        if self.reduce_lr_patience < 1:
            errors.append(f"reduce_lr_patience must be positive, got {self.reduce_lr_patience}")
        if not 0.0 < self.reduce_lr_factor < 1.0:
            errors.append(f"reduce_lr_factor must be between 0 and 1, got {self.reduce_lr_factor}")
        
        if errors:
            error_msg = "Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
            raise ValueError(error_msg)
        
        logger.info("Configuration validated successfully")
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.
        
        Returns:
            Dictionary representation of configuration
        """
        return asdict(self)
    
    def to_json(self, filepath: str):
        """
        Save configuration to JSON file.
        
        Args:
            filepath: Path to save JSON file
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        
        logger.info(f"Configuration saved to {filepath}")
    
    def to_yaml(self, filepath: str):
        """
        Save configuration to YAML file.
        
        Args:
            filepath: Path to save YAML file
        
        Raises:
            ImportError: If PyYAML is not installed
        """
        if not YAML_AVAILABLE:
            raise ImportError("PyYAML is not installed. Install with: pip install pyyaml")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
        
        logger.info(f"Configuration saved to {filepath}")
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TrainingConfig':
        """
        Create configuration from dictionary.
        
        Args:
            config_dict: Dictionary with configuration parameters
        
        Returns:
            TrainingConfig instance
        """
        return cls(**config_dict)
    
    @classmethod
    def from_json(cls, filepath: str) -> 'TrainingConfig':
        """
        Load configuration from JSON file.
        
        Args:
            filepath: Path to JSON file
        
        Returns:
            TrainingConfig instance
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
        
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        logger.info(f"Configuration loaded from {filepath}")
        return cls.from_dict(config_dict)
    
    @classmethod
    def from_yaml(cls, filepath: str) -> 'TrainingConfig':
        """
        Load configuration from YAML file.
        
        Args:
            filepath: Path to YAML file
        
        Returns:
            TrainingConfig instance
        
        Raises:
            ImportError: If PyYAML is not installed
        """
        if not YAML_AVAILABLE:
            raise ImportError("PyYAML is not installed. Install with: pip install pyyaml")
        
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
        
        with open(filepath, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        logger.info(f"Configuration loaded from {filepath}")
        return cls.from_dict(config_dict)
    
    def __str__(self) -> str:
        """String representation of configuration."""
        lines = ["TrainingConfig:"]
        for key, value in self.to_dict().items():
            lines.append(f"  {key}: {value}")
        return "\n".join(lines)


def create_argument_parser() -> argparse.ArgumentParser:
    """
    Create argument parser for command-line configuration.
    
    Returns:
        Configured ArgumentParser instance
    """
    parser = argparse.ArgumentParser(
        description='Train deepfake detection model with configurable hyperparameters',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration file
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to configuration file (JSON or YAML). Command-line args override config file.'
    )
    
    # Data configuration
    data_group = parser.add_argument_group('Data Configuration')
    data_group.add_argument('--data-dir', type=str, default='DATASET',
                           help='Path to dataset directory')
    data_group.add_argument('--validation-split', type=float, default=0.2,
                           help='Validation split ratio (0.0-1.0)')
    data_group.add_argument('--random-seed', type=int, default=42,
                           help='Random seed for reproducibility')
    
    # Model architecture
    model_group = parser.add_argument_group('Model Architecture')
    model_group.add_argument('--backbone', type=str, default='efficientnet',
                            choices=['efficientnet', 'resnet50', 'mobilenet'],
                            help='CNN backbone architecture')
    model_group.add_argument('--input-size', type=int, default=224,
                            help='Input image size (will be input_size x input_size)')
    model_group.add_argument('--dropout-rate', type=float, default=0.3,
                            help='Dropout rate for regularization (0.0-1.0)')
    
    # Training hyperparameters
    train_group = parser.add_argument_group('Training Hyperparameters')
    train_group.add_argument('--batch-size', type=int, default=32,
                            help='Batch size for training')
    train_group.add_argument('--epochs', type=int, default=50,
                            help='Number of training epochs')
    train_group.add_argument('--learning-rate', type=float, default=0.0001,
                            help='Learning rate for optimizer')
    
    # Two-phase training
    phase_group = parser.add_argument_group('Two-Phase Training')
    phase_group.add_argument('--two-phase', action='store_true',
                            help='Use two-phase training strategy')
    phase_group.add_argument('--phase1-epochs', type=int, default=10,
                            help='Epochs for phase 1 (frozen backbone)')
    phase_group.add_argument('--phase2-epochs', type=int, default=30,
                            help='Epochs for phase 2 (fine-tuning)')
    phase_group.add_argument('--phase2-learning-rate', type=float, default=0.00001,
                            help='Learning rate for phase 2')
    phase_group.add_argument('--num-layers-to-unfreeze', type=int, default=50,
                            help='Number of backbone layers to unfreeze in phase 2')
    
    # Callbacks
    callback_group = parser.add_argument_group('Training Callbacks')
    callback_group.add_argument('--early-stopping-patience', type=int, default=7,
                               help='Early stopping patience (epochs)')
    callback_group.add_argument('--reduce-lr-patience', type=int, default=3,
                               help='Reduce LR on plateau patience (epochs)')
    callback_group.add_argument('--reduce-lr-factor', type=float, default=0.5,
                               help='Factor to reduce learning rate')
    
    # Data augmentation
    aug_group = parser.add_argument_group('Data Augmentation')
    aug_group.add_argument('--no-augmentation', action='store_true',
                          help='Disable data augmentation')
    
    # Output configuration
    output_group = parser.add_argument_group('Output Configuration')
    output_group.add_argument('--model-dir', type=str, default='models',
                             help='Directory to save model checkpoints')
    output_group.add_argument('--log-dir', type=str, default='logs',
                             help='Directory for TensorBoard logs')
    
    # Performance optimization
    perf_group = parser.add_argument_group('Performance Optimization')
    perf_group.add_argument('--mixed-precision', action='store_true',
                           help='Enable mixed precision training (faster on modern GPUs)')
    
    # Experiment tracking
    exp_group = parser.add_argument_group('Experiment Tracking')
    exp_group.add_argument('--experiment-name', type=str, default=None,
                          help='Name for this experiment')
    exp_group.add_argument('--notes', type=str, default=None,
                          help='Notes about this experiment')
    
    # Save configuration
    parser.add_argument('--save-config', type=str, default=None,
                       help='Save configuration to file (JSON or YAML based on extension)')
    
    return parser


def parse_args_to_config(args: Optional[List[str]] = None) -> TrainingConfig:
    """
    Parse command-line arguments and create TrainingConfig.
    
    Args:
        args: List of command-line arguments (None = use sys.argv)
    
    Returns:
        TrainingConfig instance
    """
    parser = create_argument_parser()
    parsed_args = parser.parse_args(args)
    
    # Load base configuration from file if provided
    if parsed_args.config:
        config_path = Path(parsed_args.config)
        
        if config_path.suffix.lower() == '.json':
            config = TrainingConfig.from_json(parsed_args.config)
        elif config_path.suffix.lower() in ['.yaml', '.yml']:
            config = TrainingConfig.from_yaml(parsed_args.config)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")
        
        logger.info(f"Loaded base configuration from {parsed_args.config}")
    else:
        # Create default configuration
        config = TrainingConfig()
    
    # Override with command-line arguments (only if explicitly provided)
    # This allows config file values to be preserved for unspecified args
    args_dict = vars(parsed_args)
    
    # Map argument names to config attribute names
    arg_mapping = {
        'data_dir': 'data_dir',
        'validation_split': 'validation_split',
        'random_seed': 'random_seed',
        'backbone': 'backbone',
        'input_size': 'input_size',
        'dropout_rate': 'dropout_rate',
        'batch_size': 'batch_size',
        'epochs': 'epochs',
        'learning_rate': 'learning_rate',
        'two_phase': 'use_two_phase',
        'phase1_epochs': 'phase1_epochs',
        'phase2_epochs': 'phase2_epochs',
        'phase2_learning_rate': 'phase2_learning_rate',
        'num_layers_to_unfreeze': 'num_layers_to_unfreeze',
        'early_stopping_patience': 'early_stopping_patience',
        'reduce_lr_patience': 'reduce_lr_patience',
        'reduce_lr_factor': 'reduce_lr_factor',
        'model_dir': 'model_dir',
        'log_dir': 'log_dir',
        'mixed_precision': 'use_mixed_precision',
        'experiment_name': 'experiment_name',
        'notes': 'notes'
    }
    
    # Update config with command-line arguments
    for arg_name, config_attr in arg_mapping.items():
        if arg_name in args_dict and args_dict[arg_name] is not None:
            setattr(config, config_attr, args_dict[arg_name])
    
    # Handle special cases
    if parsed_args.no_augmentation:
        config.use_augmentation = False
    
    # Validate the final configuration
    config.validate()
    
    # Save configuration if requested
    if parsed_args.save_config:
        save_path = Path(parsed_args.save_config)
        if save_path.suffix.lower() == '.json':
            config.to_json(parsed_args.save_config)
        elif save_path.suffix.lower() in ['.yaml', '.yml']:
            config.to_yaml(parsed_args.save_config)
        else:
            raise ValueError(f"Unsupported save format: {save_path.suffix}")
    
    return config


def get_default_config() -> TrainingConfig:
    """
    Get default training configuration.
    
    Returns:
        TrainingConfig with default values
    """
    return TrainingConfig()


def create_config_template(filepath: str, format: str = 'json'):
    """
    Create a template configuration file with default values.
    
    Args:
        filepath: Path to save template file
        format: File format ('json' or 'yaml')
    """
    config = TrainingConfig()
    
    if format.lower() == 'json':
        config.to_json(filepath)
    elif format.lower() in ['yaml', 'yml']:
        config.to_yaml(filepath)
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    logger.info(f"Configuration template created at {filepath}")


# Example usage and testing
if __name__ == '__main__':
    # Example 1: Create default configuration
    print("=" * 80)
    print("Example 1: Default Configuration")
    print("=" * 80)
    config = TrainingConfig()
    print(config)
    
    # Example 2: Create custom configuration
    print("\n" + "=" * 80)
    print("Example 2: Custom Configuration")
    print("=" * 80)
    custom_config = TrainingConfig(
        backbone='resnet50',
        batch_size=64,
        learning_rate=0.001,
        use_two_phase=True
    )
    print(custom_config)
    
    # Example 3: Save and load configuration
    print("\n" + "=" * 80)
    print("Example 3: Save and Load Configuration")
    print("=" * 80)
    
    # Save to JSON
    custom_config.to_json('config_example.json')
    loaded_config = TrainingConfig.from_json('config_example.json')
    print("Loaded from JSON:")
    print(loaded_config)
    
    # Example 4: Parse command-line arguments
    print("\n" + "=" * 80)
    print("Example 4: Command-line Parsing")
    print("=" * 80)
    test_args = ['--backbone', 'mobilenet', '--batch-size', '16', '--epochs', '20']
    cli_config = parse_args_to_config(test_args)
    print(cli_config)
