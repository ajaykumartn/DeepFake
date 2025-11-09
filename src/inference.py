"""
Inference module for deepfake detection system.
Handles model loading and prediction generation for test images.
"""

import logging
import json
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.preprocessor import ImagePreprocessor

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class InferenceEngine:
    """
    InferenceEngine class for generating predictions on test images.
    
    Handles model loading, batch inference, and prediction output formatting.
    """
    
    def __init__(self, model_path: str, preprocessor: Optional[ImagePreprocessor] = None,
                 batch_size: int = 64):
        """
        Initialize InferenceEngine with trained model and preprocessor.
        
        Args:
            model_path: Path to the saved model file (e.g., 'models/best_model.h5')
            preprocessor: ImagePreprocessor instance for image preprocessing.
                         If None, creates a default preprocessor with target_size=(224, 224)
            batch_size: Default batch size for inference (32-64 recommended for optimal performance)
        
        Raises:
            FileNotFoundError: If model file doesn't exist
            Exception: If model loading fails
        """
        self.model_path = Path(model_path)
        self.default_batch_size = batch_size
        
        # Validate model file exists
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load the trained model
        logger.info(f"Loading model from {model_path}...")
        try:
            self.model = keras.models.load_model(model_path)
            logger.info("Model loaded successfully!")
            logger.info(f"Model input shape: {self.model.input_shape}")
            logger.info(f"Model output shape: {self.model.output_shape}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        # Set up preprocessor
        if preprocessor is None:
            # Create default preprocessor (no augmentation for inference)
            target_size = (224, 224)  # Default size for most models
            self.preprocessor = ImagePreprocessor(target_size=target_size, augment=False)
            logger.info(f"Created default preprocessor with target_size={target_size}")
        else:
            self.preprocessor = preprocessor
            # Ensure augmentation is disabled for inference
            self.preprocessor.augment = False
            logger.info("Using provided preprocessor (augmentation disabled)")
        
        # Label mapping: 0 -> 'fake', 1 -> 'real'
        self.label_map = {0: 'fake', 1: 'real'}
        
        logger.info(f"Default batch size for inference: {self.default_batch_size}")
    
    def predict_batch(self, images: List[np.ndarray], batch_size: Optional[int] = None) -> List[str]:
        """
        Generate predictions for a batch of images with optimized batch processing.
        
        Args:
            images: List of image arrays (raw images, not preprocessed)
            batch_size: Batch size for inference (default: uses self.default_batch_size)
                       Larger batch sizes (32-64) provide better GPU utilization
        
        Returns:
            List of prediction labels ('fake' or 'real')
        
        Raises:
            ValueError: If images list is empty or contains invalid data
            RuntimeError: If prediction fails
        """
        if not images:
            logger.warning("Empty image list provided to predict_batch")
            return []
        
        # Use default batch size if not specified
        if batch_size is None:
            batch_size = self.default_batch_size
        
        logger.info(f"Generating predictions for {len(images)} images (batch_size={batch_size})...")
        
        # Preprocess all images with error handling
        preprocessed_images = []
        failed_indices = []
        
        for idx, img in enumerate(images):
            try:
                if img is None:
                    logger.error(f"Image at index {idx} is None, skipping")
                    failed_indices.append(idx)
                    continue
                    
                preprocessed_img = self.preprocessor.preprocess_image(img)
                preprocessed_images.append(preprocessed_img)
            except Exception as e:
                logger.error(f"Failed to preprocess image at index {idx}: {e}")
                failed_indices.append(idx)
                # Use a default prediction for failed images
                continue
        
        if failed_indices:
            logger.warning(f"Failed to preprocess {len(failed_indices)} images: {failed_indices[:10]}")
            if len(failed_indices) == len(images):
                raise RuntimeError("All images failed preprocessing")
        
        if not preprocessed_images:
            raise ValueError("No valid images to process after preprocessing")
        
        # Convert to numpy array
        try:
            preprocessed_images = np.array(preprocessed_images)
            logger.info(f"Preprocessed images shape: {preprocessed_images.shape}")
        except Exception as e:
            logger.error(f"Failed to convert preprocessed images to array: {e}")
            raise RuntimeError(f"Image array conversion failed: {e}")
        
        # Generate predictions in batches with optimized batch size
        predictions = []
        num_batches = int(np.ceil(len(preprocessed_images) / batch_size))
        
        logger.info(f"Processing {num_batches} batches...")
        
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(preprocessed_images))
            batch = preprocessed_images[start_idx:end_idx]
            
            try:
                # Get model predictions (probabilities for each class)
                # Using batch_size parameter for predict to optimize GPU utilization
                batch_preds = self.model.predict(batch, batch_size=len(batch), verbose=0)
                
                # Validate prediction output shape
                if batch_preds.shape[0] != len(batch):
                    raise RuntimeError(
                        f"Prediction output size mismatch: expected {len(batch)}, got {batch_preds.shape[0]}"
                    )
                
                # Convert probabilities to class labels
                batch_labels = np.argmax(batch_preds, axis=1)
                
                # Map numeric labels to string labels
                batch_predictions = [self.label_map[label] for label in batch_labels]
                predictions.extend(batch_predictions)
                
                if (i + 1) % 5 == 0 or (i + 1) == num_batches:
                    logger.info(f"  Processed batch {i + 1}/{num_batches} ({len(predictions)}/{len(preprocessed_images)} images)")
                    
            except Exception as e:
                logger.error(f"Error processing batch {i + 1}/{num_batches}: {e}")
                # For failed batch, add default predictions to maintain index alignment
                logger.warning(f"Using fallback predictions for batch {i + 1}")
                fallback_predictions = ['fake'] * len(batch)  # Default to 'fake' for failed predictions
                predictions.extend(fallback_predictions)
        
        # Handle failed preprocessing by inserting default predictions
        if failed_indices:
            logger.warning(f"Inserting default predictions for {len(failed_indices)} failed images")
            for idx in sorted(failed_indices):
                predictions.insert(idx, 'fake')  # Default prediction for failed images
        
        logger.info(f"Predictions generated successfully!")
        logger.info(f"  Total predictions: {len(predictions)}")
        logger.info(f"  Failed images: {len(failed_indices)}")
        
        return predictions

    def predict_test_set(self, test_images: List[np.ndarray], 
                        start_index: int = 1) -> List[Dict[str, any]]:
        """
        Generate predictions for all test images with proper indexing and validation.
        
        Args:
            test_images: List of test image arrays
            start_index: Starting index for predictions (default: 1)
        
        Returns:
            List of dictionaries with 'index' and 'prediction' keys
            Example: [{"index": 1, "prediction": "fake"}, {"index": 2, "prediction": "real"}, ...]
        
        Raises:
            ValueError: If test_images is empty or invalid
            RuntimeError: If prediction generation fails
        """
        if not test_images:
            raise ValueError("test_images list is empty")
        
        logger.info(f"Generating predictions for test set ({len(test_images)} images)...")
        logger.info(f"  Starting index: {start_index}")
        
        try:
            # Generate predictions with error handling
            predictions = self.predict_batch(test_images)
            
            # Verify prediction count matches input count
            if len(predictions) != len(test_images):
                logger.error(
                    f"Prediction count mismatch: expected {len(test_images)}, got {len(predictions)}"
                )
                raise RuntimeError(
                    f"Prediction count mismatch: expected {len(test_images)}, got {len(predictions)}"
                )
            
        except Exception as e:
            logger.error(f"Failed to generate predictions: {e}")
            raise RuntimeError(f"Prediction generation failed: {e}")
        
        # Format predictions with indices
        formatted_predictions = []
        for i, pred in enumerate(predictions):
            formatted_predictions.append({
                "index": start_index + i,
                "prediction": pred
            })
        
        logger.info(f"Test set predictions complete!")
        logger.info(f"  Total predictions: {len(formatted_predictions)}")
        logger.info(f"  Index range: {start_index} to {start_index + len(formatted_predictions) - 1}")
        
        # Log prediction distribution statistics
        fake_count = sum(1 for p in predictions if p == 'fake')
        real_count = sum(1 for p in predictions if p == 'real')
        invalid_count = len(predictions) - fake_count - real_count
        
        logger.info(f"\n  Prediction Statistics:")
        logger.info(f"    Fake: {fake_count} ({fake_count / len(predictions) * 100:.2f}%)")
        logger.info(f"    Real: {real_count} ({real_count / len(predictions) * 100:.2f}%)")
        
        if invalid_count > 0:
            logger.warning(f"    Invalid: {invalid_count} predictions")
        
        # Verify no duplicate indices
        indices = [p['index'] for p in formatted_predictions]
        if len(indices) != len(set(indices)):
            logger.error("Duplicate indices detected in formatted predictions!")
            raise RuntimeError("Duplicate indices in predictions")
        
        # Verify sequential indices
        expected_indices = list(range(start_index, start_index + len(formatted_predictions)))
        if indices != expected_indices:
            logger.warning("Indices are not sequential")
            logger.warning(f"  Expected: {expected_indices[0]} to {expected_indices[-1]}")
            logger.warning(f"  Got: {indices[0]} to {indices[-1]}")
        
        return formatted_predictions
    
    def predict_single(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Generate prediction for a single image with confidence score.
        
        Args:
            image: Single image array
        
        Returns:
            Tuple of (prediction_label, confidence_score)
            - prediction_label: 'fake' or 'real'
            - confidence_score: Probability of the predicted class (0-1)
        """
        # Preprocess image
        preprocessed_img = self.preprocessor.preprocess_image(image)
        
        # Add batch dimension
        batch = np.expand_dims(preprocessed_img, axis=0)
        
        # Get prediction probabilities
        pred_probs = self.model.predict(batch, verbose=0)[0]
        
        # Get predicted class and confidence
        predicted_class = np.argmax(pred_probs)
        confidence = pred_probs[predicted_class]
        
        # Map to label
        prediction_label = self.label_map[predicted_class]
        
        return prediction_label, float(confidence)
    
    def save_predictions(self, predictions: List[Dict[str, any]], 
                        output_path: str = 'tnajaykumar563_prediction.json'):
        """
        Save predictions to JSON file in the required format with validation.
        
        Args:
            predictions: List of prediction dictionaries with 'index' and 'prediction' keys
            output_path: Path to save the JSON file (default: 'tnajaykumar563_prediction.json')
        
        Raises:
            ValueError: If predictions format is invalid
            IOError: If file cannot be written
        """
        logger.info(f"Saving predictions to {output_path}...")
        
        # Validate predictions format before saving
        try:
            self._validate_predictions(predictions)
            logger.info("✓ Predictions format validated")
        except ValueError as e:
            logger.error(f"Prediction validation failed: {e}")
            raise
        
        # Create output directory if it doesn't exist
        output_file = Path(output_path)
        try:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            logger.info(f"✓ Output directory ready: {output_file.parent}")
        except Exception as e:
            logger.error(f"Failed to create output directory: {e}")
            raise IOError(f"Cannot create output directory: {e}")
        
        # Save to JSON file with error handling
        try:
            with open(output_file, 'w') as f:
                json.dump(predictions, f, indent=2)
            
            # Verify file was written successfully
            if not output_file.exists():
                raise IOError(f"File was not created: {output_path}")
            
            file_size = output_file.stat().st_size
            logger.info(f"✓ Predictions saved successfully to {output_path}")
            logger.info(f"  Total entries: {len(predictions)}")
            logger.info(f"  File size: {file_size:,} bytes")
            
            # Log prediction statistics
            fake_count = sum(1 for p in predictions if p['prediction'] == 'fake')
            real_count = sum(1 for p in predictions if p['prediction'] == 'real')
            logger.info(f"  Distribution: {fake_count} fake ({fake_count/len(predictions)*100:.1f}%), "
                       f"{real_count} real ({real_count/len(predictions)*100:.1f}%)")
            
        except IOError as e:
            logger.error(f"Failed to write predictions file: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error saving predictions: {e}")
            raise IOError(f"Failed to save predictions: {e}")
    
    def _validate_predictions(self, predictions: List[Dict[str, any]]):
        """
        Validate predictions format before saving with comprehensive checks.
        
        Args:
            predictions: List of prediction dictionaries
        
        Raises:
            ValueError: If predictions format is invalid
        """
        if not isinstance(predictions, list):
            raise ValueError(f"Predictions must be a list, got {type(predictions)}")
        
        if not predictions:
            raise ValueError("Predictions list is empty")
        
        # Check each prediction entry
        seen_indices = set()
        invalid_predictions = []
        
        for i, pred in enumerate(predictions):
            # Check if entry is a dictionary
            if not isinstance(pred, dict):
                raise ValueError(f"Prediction entry {i} must be a dict, got {type(pred)}")
            
            # Check required keys
            if 'index' not in pred:
                raise ValueError(f"Prediction entry {i} missing 'index' key")
            if 'prediction' not in pred:
                raise ValueError(f"Prediction entry {i} missing 'prediction' key")
            
            # Check for extra keys (warning only)
            expected_keys = {'index', 'prediction'}
            extra_keys = set(pred.keys()) - expected_keys
            if extra_keys:
                logger.warning(f"Prediction entry {i} has extra keys: {extra_keys}")
            
            # Validate index
            index = pred['index']
            if not isinstance(index, int):
                raise ValueError(f"Index must be an integer, got {type(index)} at entry {i}")
            
            if index <= 0:
                raise ValueError(f"Index must be positive, got {index} at entry {i}")
            
            # Check for duplicate indices
            if index in seen_indices:
                raise ValueError(f"Duplicate index {index} found at entry {i}")
            seen_indices.add(index)
            
            # Validate prediction value
            prediction = pred['prediction']
            if not isinstance(prediction, str):
                raise ValueError(
                    f"Prediction must be a string, got {type(prediction)} at entry {i}"
                )
            
            if prediction not in ['fake', 'real']:
                invalid_predictions.append((index, prediction))
                raise ValueError(
                    f"Prediction must be 'fake' or 'real', got '{prediction}' at index {index}"
                )
        
        # Check for missing indices in sequence
        if seen_indices:
            indices = sorted(list(seen_indices))
            min_idx = indices[0]
            max_idx = indices[-1]
            expected_indices = set(range(min_idx, max_idx + 1))
            missing_indices = expected_indices - seen_indices
            
            if missing_indices:
                missing_list = sorted(list(missing_indices))
                if len(missing_list) <= 10:
                    raise ValueError(f"Missing indices in sequence: {missing_list}")
                else:
                    raise ValueError(
                        f"Missing {len(missing_list)} indices in sequence: "
                        f"{missing_list[:10]}... (showing first 10)"
                    )
            
            # Check for sequential indices (warning if not starting at 1)
            if min_idx != 1:
                logger.warning(
                    f"Indices do not start at 1. First index: {min_idx}"
                )
            
            # Verify count matches range
            expected_count = max_idx - min_idx + 1
            if len(predictions) != expected_count:
                raise ValueError(
                    f"Prediction count ({len(predictions)}) does not match index range "
                    f"({min_idx}-{max_idx}, expected {expected_count} entries)"
                )
        
        logger.info(f"✓ Predictions validation passed: {len(predictions)} entries, "
                   f"indices {min(seen_indices)}-{max(seen_indices)}")
    
    def validate_output_format(self, output_path: str, expected_count: int = 500) -> bool:
        """
        Validate that the saved predictions file matches requirements with comprehensive checks.
        
        Validates:
        - File exists and is readable
        - Valid JSON format
        - Correct number of predictions
        - All indices present (1 to expected_count)
        - No missing or duplicate indices
        - All predictions are valid ('fake' or 'real')
        
        Args:
            output_path: Path to the predictions JSON file
            expected_count: Expected number of predictions (default: 500 for test set)
        
        Returns:
            True if validation passes, False otherwise
        """
        logger.info(f"\nValidating output file: {output_path}")
        logger.info(f"Expected count: {expected_count}")
        
        # Check if file exists
        if not Path(output_path).exists():
            logger.error(f"✗ Output file not found: {output_path}")
            return False
        
        # Check file size
        file_size = Path(output_path).stat().st_size
        logger.info(f"File size: {file_size:,} bytes")
        
        if file_size == 0:
            logger.error("✗ Output file is empty")
            return False
        
        try:
            # Load and parse JSON file
            try:
                with open(output_path, 'r') as f:
                    predictions = json.load(f)
                logger.info("✓ JSON file loaded successfully")
            except json.JSONDecodeError as e:
                logger.error(f"✗ Invalid JSON format: {e}")
                return False
            
            # Validate predictions structure
            try:
                self._validate_predictions(predictions)
                logger.info("✓ Predictions structure validated")
            except ValueError as e:
                logger.error(f"✗ Validation error: {e}")
                return False
            
            # Check count matches expected
            if len(predictions) != expected_count:
                logger.error(
                    f"✗ Count mismatch: expected {expected_count} predictions, found {len(predictions)}"
                )
                return False
            logger.info(f"✓ Prediction count correct: {len(predictions)}")
            
            # Check indices range (must be 1 to expected_count)
            indices = [p['index'] for p in predictions]
            expected_range = list(range(1, expected_count + 1))
            
            if sorted(indices) != expected_range:
                missing = set(expected_range) - set(indices)
                extra = set(indices) - set(expected_range)
                
                if missing:
                    logger.error(f"✗ Missing indices: {sorted(list(missing))[:20]}")
                if extra:
                    logger.error(f"✗ Extra indices: {sorted(list(extra))[:20]}")
                
                logger.error(
                    f"✗ Index range mismatch: expected 1-{expected_count}, "
                    f"found {min(indices)}-{max(indices)}"
                )
                return False
            
            logger.info(f"✓ Index range correct: 1 to {expected_count}")
            
            # Validate all predictions are 'fake' or 'real'
            invalid_preds = [
                (p['index'], p['prediction']) 
                for p in predictions 
                if p['prediction'] not in ['fake', 'real']
            ]
            
            if invalid_preds:
                logger.error(f"✗ Found {len(invalid_preds)} invalid predictions:")
                for idx, pred in invalid_preds[:10]:
                    logger.error(f"  Index {idx}: '{pred}'")
                return False
            
            logger.info("✓ All predictions are valid ('fake' or 'real')")
            
            # Log prediction distribution statistics
            fake_count = sum(1 for p in predictions if p['prediction'] == 'fake')
            real_count = sum(1 for p in predictions if p['prediction'] == 'real')
            
            logger.info("\n" + "=" * 60)
            logger.info("VALIDATION SUMMARY")
            logger.info("=" * 60)
            logger.info(f"✓ Total predictions: {len(predictions)}")
            logger.info(f"✓ Index range: {min(indices)} to {max(indices)}")
            logger.info(f"✓ Prediction distribution:")
            logger.info(f"    Fake: {fake_count} ({fake_count/len(predictions)*100:.1f}%)")
            logger.info(f"    Real: {real_count} ({real_count/len(predictions)*100:.1f}%)")
            logger.info("=" * 60)
            logger.info("✓ OUTPUT VALIDATION PASSED")
            logger.info("=" * 60)
            
            return True
            
        except FileNotFoundError:
            logger.error(f"✗ Output file not found: {output_path}")
            return False
        except PermissionError:
            logger.error(f"✗ Permission denied reading file: {output_path}")
            return False
        except Exception as e:
            logger.error(f"✗ Validation failed with unexpected error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False


# Utility function for quick inference
def run_inference(model_path: str,
                 test_images: List[np.ndarray],
                 output_path: str = 'tnajaykumar563_prediction.json',
                 batch_size: int = 32,
                 target_size: Tuple[int, int] = (224, 224)) -> List[Dict[str, any]]:
    """
    Utility function to quickly run inference on test images.
    
    Args:
        model_path: Path to the saved model file
        test_images: List of test image arrays
        output_path: Path to save predictions JSON
        batch_size: Batch size for inference
        target_size: Target image size for preprocessing
    
    Returns:
        List of prediction dictionaries
    """
    # Create preprocessor
    preprocessor = ImagePreprocessor(target_size=target_size, augment=False)
    
    # Create inference engine
    engine = InferenceEngine(model_path=model_path, preprocessor=preprocessor)
    
    # Generate predictions
    predictions = engine.predict_test_set(test_images)
    
    # Save predictions
    engine.save_predictions(predictions, output_path=output_path)
    
    # Validate output
    engine.validate_output_format(output_path, expected_count=len(test_images))
    
    return predictions
