"""
Data loading module for deepfake detection system.
Handles loading images and labels from the CIFAKE dataset.
"""

import os
import json
import logging
from typing import Tuple, List, Dict, Optional
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataLoader:
    """
    DataLoader class for reading images and labels from the CIFAKE dataset.
    
    Handles loading training images (fake and real), test images, and parsing
    prediction JSON files to extract labels.
    """
    
    def __init__(self, data_dir: str = "DATASET"):
        """
        Initialize DataLoader with path to dataset directory.
        
        Args:
            data_dir: Path to the DATASET directory containing images and JSON files
        """
        self.data_dir = Path(data_dir)
        self.fake_images_dir = self.data_dir / "fake_cifake_images"
        self.real_images_dir = self.data_dir / "real_cifake_images"
        self.test_images_dir = self.data_dir / "test"
        self.fake_preds_json = self.data_dir / "fake_cifake_preds.json"
        self.real_preds_json = self.data_dir / "real_cifake_preds.json"
        
        logger.info(f"DataLoader initialized with data directory: {self.data_dir}")
    
    def parse_predictions_json(self, json_path: Path) -> Dict[int, str]:
        """
        Parse prediction JSON file to extract labels.
        
        Args:
            json_path: Path to the JSON file containing predictions
            
        Returns:
            Dictionary mapping image index to prediction label ('fake' or 'real')
            
        Raises:
            FileNotFoundError: If JSON file doesn't exist
            json.JSONDecodeError: If JSON file is malformed
        """
        try:
            if not json_path.exists():
                raise FileNotFoundError(f"JSON file not found: {json_path}")
            
            with open(json_path, 'r') as f:
                predictions = json.load(f)
            
            # Validate JSON structure
            if not isinstance(predictions, list):
                raise ValueError(f"Expected list in JSON file, got {type(predictions)}")
            
            # Create index to prediction mapping
            pred_dict = {}
            for entry in predictions:
                if not isinstance(entry, dict):
                    logger.warning(f"Skipping invalid entry in {json_path}: {entry}")
                    continue
                
                if 'index' not in entry or 'prediction' not in entry:
                    logger.warning(f"Skipping entry missing required fields: {entry}")
                    continue
                
                index = entry['index']
                prediction = entry['prediction']
                
                if prediction not in ['fake', 'real']:
                    logger.warning(f"Invalid prediction value '{prediction}' for index {index}")
                    continue
                
                pred_dict[index] = prediction
            
            logger.info(f"Parsed {len(pred_dict)} predictions from {json_path.name}")
            return pred_dict
            
        except FileNotFoundError as e:
            logger.error(f"File not found: {e}")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing JSON file {json_path}: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error parsing {json_path}: {e}")
            raise

    def _load_single_image(self, img_path: Path) -> Optional[np.ndarray]:
        """
        Load a single image file.
        
        Args:
            img_path: Path to image file
            
        Returns:
            Image array or None if loading fails
        """
        try:
            # Load image using PIL
            img = Image.open(img_path)
            
            # Convert to RGB if necessary (handles RGBA, grayscale, etc.)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Convert to numpy array
            img_array = np.array(img)
            
            return img_array
            
        except Exception as e:
            logger.warning(f"Error loading image {img_path}: {e}")
            return None
    
    def _load_images_from_directory(self, directory: Path, label: Optional[int] = None,
                                    use_parallel: bool = True, max_workers: int = 4) -> Tuple[List[np.ndarray], List[int], List[str]]:
        """
        Load all PNG images from a directory with optional parallel processing.
        
        Args:
            directory: Path to directory containing images
            label: Optional label to assign to all images (0=fake, 1=real, None=no label)
            use_parallel: Whether to use parallel image loading (default: True)
            max_workers: Number of parallel workers for image loading (default: 4)
            
        Returns:
            Tuple of (images, labels, file_paths)
            - images: List of image arrays
            - labels: List of labels (empty if label is None)
            - file_paths: List of file paths
        """
        images = []
        labels = []
        file_paths = []
        
        if not directory.exists():
            logger.error(f"Directory not found: {directory}")
            return images, labels, file_paths
        
        # Get all PNG files sorted by name
        image_files = sorted(directory.glob("*.png"))
        
        if not image_files:
            logger.warning(f"No PNG files found in {directory}")
            return images, labels, file_paths
        
        logger.info(f"Loading {len(image_files)} images from {directory.name}...")
        
        if use_parallel and len(image_files) > 10:
            # Use parallel loading for better performance
            logger.info(f"Using parallel image loading with {max_workers} workers")
            
            loaded_count = 0
            error_count = 0
            
            # Create a thread pool for parallel image loading
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all image loading tasks
                future_to_path = {executor.submit(self._load_single_image, img_path): img_path 
                                 for img_path in image_files}
                
                # Process completed tasks
                for future in as_completed(future_to_path):
                    img_path = future_to_path[future]
                    try:
                        img_array = future.result()
                        
                        if img_array is not None:
                            images.append(img_array)
                            file_paths.append(str(img_path))
                            
                            if label is not None:
                                labels.append(label)
                            
                            loaded_count += 1
                        else:
                            error_count += 1
                            
                    except Exception as e:
                        logger.warning(f"Error processing image {img_path}: {e}")
                        error_count += 1
                        continue
                    
                    # Log progress every 100 images
                    if loaded_count % 100 == 0:
                        logger.info(f"  Loaded {loaded_count}/{len(image_files)} images...")
        else:
            # Use sequential loading for small datasets
            loaded_count = 0
            error_count = 0
            
            for img_path in image_files:
                img_array = self._load_single_image(img_path)
                
                if img_array is not None:
                    images.append(img_array)
                    file_paths.append(str(img_path))
                    
                    if label is not None:
                        labels.append(label)
                    
                    loaded_count += 1
                else:
                    error_count += 1
        
        logger.info(f"Successfully loaded {loaded_count} images from {directory.name}")
        if error_count > 0:
            logger.warning(f"Failed to load {error_count} images from {directory.name}")
        
        return images, labels, file_paths
    
    def load_training_data(self) -> Tuple[List[np.ndarray], List[int], List[str]]:
        """
        Load all training images and labels from fake and real directories.
        
        Returns:
            Tuple of (images, labels, file_paths)
            - images: List of image arrays
            - labels: List of labels (0=fake, 1=real)
            - file_paths: List of file paths
        """
        logger.info("Loading training data...")
        
        # Load fake images (label=0)
        fake_images, fake_labels, fake_paths = self._load_images_from_directory(
            self.fake_images_dir, label=0
        )
        
        # Load real images (label=1)
        real_images, real_labels, real_paths = self._load_images_from_directory(
            self.real_images_dir, label=1
        )
        
        # Combine fake and real data
        all_images = fake_images + real_images
        all_labels = fake_labels + real_labels
        all_paths = fake_paths + real_paths
        
        logger.info(f"Total training images loaded: {len(all_images)}")
        logger.info(f"  - Fake images: {len(fake_images)}")
        logger.info(f"  - Real images: {len(real_images)}")
        
        return all_images, all_labels, all_paths
    
    def load_test_data(self) -> Tuple[List[np.ndarray], List[str]]:
        """
        Load all test images from test directory.
        
        Returns:
            Tuple of (images, file_paths)
            - images: List of image arrays
            - file_paths: List of file paths
        """
        logger.info("Loading test data...")
        
        images, _, file_paths = self._load_images_from_directory(
            self.test_images_dir, label=None
        )
        
        logger.info(f"Total test images loaded: {len(images)}")
        
        return images, file_paths

    def validate_dataset(self) -> Dict[str, any]:
        """
        Validate the dataset and perform quality checks.
        
        Checks:
        - Expected number of images (1000 fake, 1000 real, 500 test)
        - Corrupted or unreadable images
        - JSON structure and completeness
        - Image statistics (dimensions, color channels, file sizes)
        
        Returns:
            Dictionary containing validation results and statistics
        """
        logger.info("Validating dataset...")
        
        validation_results = {
            'fake_images': {},
            'real_images': {},
            'test_images': {},
            'fake_predictions': {},
            'real_predictions': {},
            'issues': []
        }
        
        # Validate fake images
        fake_count, fake_stats = self._validate_image_directory(
            self.fake_images_dir, expected_count=1000
        )
        validation_results['fake_images'] = {
            'count': fake_count,
            'expected': 1000,
            'stats': fake_stats
        }
        if fake_count != 1000:
            validation_results['issues'].append(
                f"Expected 1000 fake images, found {fake_count}"
            )
        
        # Validate real images
        real_count, real_stats = self._validate_image_directory(
            self.real_images_dir, expected_count=1000
        )
        validation_results['real_images'] = {
            'count': real_count,
            'expected': 1000,
            'stats': real_stats
        }
        if real_count != 1000:
            validation_results['issues'].append(
                f"Expected 1000 real images, found {real_count}"
            )
        
        # Validate test images
        test_count, test_stats = self._validate_image_directory(
            self.test_images_dir, expected_count=500
        )
        validation_results['test_images'] = {
            'count': test_count,
            'expected': 500,
            'stats': test_stats
        }
        if test_count != 500:
            validation_results['issues'].append(
                f"Expected 500 test images, found {test_count}"
            )
        
        # Validate fake predictions JSON
        try:
            fake_preds = self.parse_predictions_json(self.fake_preds_json)
            validation_results['fake_predictions'] = {
                'count': len(fake_preds),
                'expected': 1000,
                'valid': True
            }
            if len(fake_preds) != 1000:
                validation_results['issues'].append(
                    f"Expected 1000 fake predictions, found {len(fake_preds)}"
                )
        except Exception as e:
            validation_results['fake_predictions'] = {
                'valid': False,
                'error': str(e)
            }
            validation_results['issues'].append(f"Error parsing fake predictions: {e}")
        
        # Validate real predictions JSON
        try:
            real_preds = self.parse_predictions_json(self.real_preds_json)
            validation_results['real_predictions'] = {
                'count': len(real_preds),
                'expected': 1000,
                'valid': True
            }
            if len(real_preds) != 1000:
                validation_results['issues'].append(
                    f"Expected 1000 real predictions, found {len(real_preds)}"
                )
        except Exception as e:
            validation_results['real_predictions'] = {
                'valid': False,
                'error': str(e)
            }
            validation_results['issues'].append(f"Error parsing real predictions: {e}")
        
        # Summary
        if not validation_results['issues']:
            logger.info("✓ Dataset validation passed - all checks successful")
        else:
            logger.warning(f"⚠ Dataset validation found {len(validation_results['issues'])} issues:")
            for issue in validation_results['issues']:
                logger.warning(f"  - {issue}")
        
        return validation_results
    
    def _validate_image_directory(self, directory: Path, expected_count: int) -> Tuple[int, Dict]:
        """
        Validate images in a directory and collect statistics.
        
        Args:
            directory: Path to directory containing images
            expected_count: Expected number of images
            
        Returns:
            Tuple of (valid_count, statistics_dict)
        """
        stats = {
            'dimensions': {},
            'color_channels': {},
            'file_sizes': [],
            'corrupted': []
        }
        
        if not directory.exists():
            logger.error(f"Directory not found: {directory}")
            return 0, stats
        
        image_files = list(directory.glob("*.png"))
        valid_count = 0
        
        for img_path in image_files:
            try:
                # Try to open and validate image
                img = Image.open(img_path)
                img.verify()  # Verify image integrity
                
                # Reopen after verify (verify closes the file)
                img = Image.open(img_path)
                
                # Collect statistics
                width, height = img.size
                dim_key = f"{width}x{height}"
                stats['dimensions'][dim_key] = stats['dimensions'].get(dim_key, 0) + 1
                
                mode = img.mode
                stats['color_channels'][mode] = stats['color_channels'].get(mode, 0) + 1
                
                file_size = img_path.stat().st_size
                stats['file_sizes'].append(file_size)
                
                valid_count += 1
                
            except Exception as e:
                logger.warning(f"Corrupted or unreadable image: {img_path} - {e}")
                stats['corrupted'].append(str(img_path))
        
        # Calculate file size statistics
        if stats['file_sizes']:
            stats['avg_file_size'] = np.mean(stats['file_sizes'])
            stats['min_file_size'] = np.min(stats['file_sizes'])
            stats['max_file_size'] = np.max(stats['file_sizes'])
            del stats['file_sizes']  # Remove raw list to keep output clean
        
        return valid_count, stats
    
    def log_dataset_statistics(self):
        """
        Log comprehensive dataset statistics.
        """
        logger.info("=" * 60)
        logger.info("DATASET STATISTICS")
        logger.info("=" * 60)
        
        validation_results = self.validate_dataset()
        
        # Log fake images stats
        fake_info = validation_results['fake_images']
        logger.info(f"\nFake Images:")
        logger.info(f"  Count: {fake_info['count']} / {fake_info['expected']}")
        if 'stats' in fake_info and fake_info['stats']:
            self._log_image_stats(fake_info['stats'])
        
        # Log real images stats
        real_info = validation_results['real_images']
        logger.info(f"\nReal Images:")
        logger.info(f"  Count: {real_info['count']} / {real_info['expected']}")
        if 'stats' in real_info and real_info['stats']:
            self._log_image_stats(real_info['stats'])
        
        # Log test images stats
        test_info = validation_results['test_images']
        logger.info(f"\nTest Images:")
        logger.info(f"  Count: {test_info['count']} / {test_info['expected']}")
        if 'stats' in test_info and test_info['stats']:
            self._log_image_stats(test_info['stats'])
        
        # Log prediction stats
        fake_preds = validation_results['fake_predictions']
        real_preds = validation_results['real_predictions']
        logger.info(f"\nPrediction Files:")
        logger.info(f"  Fake predictions: {fake_preds.get('count', 'N/A')} / {fake_preds.get('expected', 'N/A')}")
        logger.info(f"  Real predictions: {real_preds.get('count', 'N/A')} / {real_preds.get('expected', 'N/A')}")
        
        logger.info("=" * 60)
        
        return validation_results
    
    def _log_image_stats(self, stats: Dict):
        """Helper method to log image statistics."""
        if 'dimensions' in stats and stats['dimensions']:
            logger.info(f"  Dimensions: {stats['dimensions']}")
        if 'color_channels' in stats and stats['color_channels']:
            logger.info(f"  Color channels: {stats['color_channels']}")
        if 'avg_file_size' in stats:
            logger.info(f"  Avg file size: {stats['avg_file_size'] / 1024:.2f} KB")
            logger.info(f"  File size range: {stats['min_file_size'] / 1024:.2f} - {stats['max_file_size'] / 1024:.2f} KB")
        if 'corrupted' in stats and stats['corrupted']:
            logger.info(f"  Corrupted files: {len(stats['corrupted'])}")
