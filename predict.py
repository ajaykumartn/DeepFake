"""
Main prediction script for deepfake detection model.

This script generates predictions for test images:
1. Load trained model weights
2. Load and preprocess test images
3. Generate predictions
4. Format and save predictions as JSON
5. Validate output format

Requirements implemented:
- 8.1: Load test images from test directory
- 8.2: Apply same preprocessing as training images
- 8.3: Process all test images
- 8.4: Map numeric outputs to "fake"/"real" labels
- 8.5: Generate predictions in sequential order
- 9.1: Format predictions as JSON array of objects
- 9.2: Include "index" and "prediction" fields
- 9.3: Include prediction values as "fake" or "real"
- 9.4: Save as tnajaykumar563_prediction.json
- 9.5: Validate output contains exactly 500 entries with indices 1-500
"""

import argparse
import logging
import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Set

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('prediction.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def parse_arguments():
    """
    Parse command-line arguments for prediction script.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='Generate predictions for test images using trained deepfake detection model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--model-path',
        type=str,
        required=True,
        help='Path to trained model weights file (e.g., models/best_model.h5)'
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default='DATASET',
        help='Path to dataset directory containing test images'
    )
    
    parser.add_argument(
        '--output-path',
        type=str,
        default='outputs/tnajaykumar563_prediction.json',
        help='Path to save predictions JSON file'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        help='Batch size for inference (32-64 recommended for optimal performance)'
    )
    
    parser.add_argument(
        '--target-size',
        type=int,
        nargs=2,
        default=[224, 224],
        metavar=('HEIGHT', 'WIDTH'),
        help='Target image size for preprocessing (height width)'
    )
    
    parser.add_argument(
        '--expected-count',
        type=int,
        default=500,
        help='Expected number of test images to process'
    )
    
    parser.add_argument(
        '--validate-only',
        action='store_true',
        help='Only validate existing predictions file without generating new predictions'
    )
    
    return parser.parse_args()


def validate_predictions_comprehensive(predictions: List[Dict], expected_count: int = 500) -> Dict[str, any]:
    """
    Perform comprehensive validation of predictions.
    
    Validates:
    - All test images are processed (expected_count entries)
    - No missing indices
    - No duplicate indices
    - Indices are in expected range (1 to expected_count)
    - All predictions are valid ('fake' or 'real')
    - JSON structure is correct
    
    Args:
        predictions: List of prediction dictionaries
        expected_count: Expected number of predictions (default: 500)
    
    Returns:
        Dictionary with validation results and statistics
    """
    validation_results = {
        'valid': True,
        'errors': [],
        'warnings': [],
        'statistics': {}
    }
    
    # Check if predictions is a list
    if not isinstance(predictions, list):
        validation_results['valid'] = False
        validation_results['errors'].append(f"Predictions must be a list, got {type(predictions)}")
        return validation_results
    
    # Check count
    actual_count = len(predictions)
    validation_results['statistics']['total_predictions'] = actual_count
    
    if actual_count != expected_count:
        validation_results['valid'] = False
        validation_results['errors'].append(
            f"Expected {expected_count} predictions, found {actual_count}"
        )
    
    # Track indices and predictions
    seen_indices: Set[int] = set()
    fake_count = 0
    real_count = 0
    invalid_predictions = []
    
    # Validate each prediction entry
    for i, pred in enumerate(predictions):
        # Check if entry is a dictionary
        if not isinstance(pred, dict):
            validation_results['valid'] = False
            validation_results['errors'].append(
                f"Entry {i} must be a dict, got {type(pred)}"
            )
            continue
        
        # Check required keys
        if 'index' not in pred:
            validation_results['valid'] = False
            validation_results['errors'].append(f"Entry {i} missing 'index' key")
            continue
        
        if 'prediction' not in pred:
            validation_results['valid'] = False
            validation_results['errors'].append(f"Entry {i} missing 'prediction' key")
            continue
        
        # Validate index
        index = pred['index']
        if not isinstance(index, int):
            validation_results['valid'] = False
            validation_results['errors'].append(
                f"Index at entry {i} must be an integer, got {type(index)}"
            )
            continue
        
        # Check for duplicate indices
        if index in seen_indices:
            validation_results['valid'] = False
            validation_results['errors'].append(f"Duplicate index {index} found")
        else:
            seen_indices.add(index)
        
        # Check index range
        if index < 1 or index > expected_count:
            validation_results['valid'] = False
            validation_results['errors'].append(
                f"Index {index} out of expected range [1, {expected_count}]"
            )
        
        # Validate prediction value
        prediction = pred['prediction']
        if prediction not in ['fake', 'real']:
            validation_results['valid'] = False
            validation_results['errors'].append(
                f"Invalid prediction '{prediction}' at index {index}. Must be 'fake' or 'real'"
            )
            invalid_predictions.append(index)
        elif prediction == 'fake':
            fake_count += 1
        elif prediction == 'real':
            real_count += 1
    
    # Check for missing indices
    if seen_indices:
        expected_indices = set(range(1, expected_count + 1))
        missing_indices = expected_indices - seen_indices
        
        if missing_indices:
            validation_results['valid'] = False
            missing_list = sorted(list(missing_indices))
            if len(missing_list) <= 10:
                validation_results['errors'].append(
                    f"Missing indices: {missing_list}"
                )
            else:
                validation_results['errors'].append(
                    f"Missing {len(missing_list)} indices: {missing_list[:10]}... (showing first 10)"
                )
        
        # Check for extra indices
        extra_indices = seen_indices - expected_indices
        if extra_indices:
            validation_results['warnings'].append(
                f"Found {len(extra_indices)} indices outside expected range: {sorted(list(extra_indices))[:10]}"
            )
    
    # Add statistics
    validation_results['statistics']['fake_count'] = fake_count
    validation_results['statistics']['real_count'] = real_count
    validation_results['statistics']['fake_percentage'] = (fake_count / actual_count * 100) if actual_count > 0 else 0
    validation_results['statistics']['real_percentage'] = (real_count / actual_count * 100) if actual_count > 0 else 0
    validation_results['statistics']['unique_indices'] = len(seen_indices)
    validation_results['statistics']['duplicate_count'] = actual_count - len(seen_indices)
    
    if seen_indices:
        validation_results['statistics']['index_range'] = {
            'min': min(seen_indices),
            'max': max(seen_indices)
        }
    
    return validation_results


def log_validation_results(validation_results: Dict[str, any]):
    """
    Log validation results in a formatted way.
    
    Args:
        validation_results: Dictionary with validation results
    """
    logger.info("\n" + "=" * 80)
    logger.info("VALIDATION RESULTS")
    logger.info("=" * 80)
    
    # Log statistics
    stats = validation_results.get('statistics', {})
    if stats:
        logger.info("\nStatistics:")
        logger.info(f"  Total predictions: {stats.get('total_predictions', 'N/A')}")
        logger.info(f"  Unique indices: {stats.get('unique_indices', 'N/A')}")
        logger.info(f"  Duplicate indices: {stats.get('duplicate_count', 'N/A')}")
        
        if 'index_range' in stats:
            idx_range = stats['index_range']
            logger.info(f"  Index range: {idx_range['min']} to {idx_range['max']}")
        
        logger.info(f"\n  Prediction distribution:")
        logger.info(f"    Fake: {stats.get('fake_count', 0)} ({stats.get('fake_percentage', 0):.1f}%)")
        logger.info(f"    Real: {stats.get('real_count', 0)} ({stats.get('real_percentage', 0):.1f}%)")
    
    # Log warnings
    warnings = validation_results.get('warnings', [])
    if warnings:
        logger.warning(f"\n⚠ Warnings ({len(warnings)}):")
        for warning in warnings:
            logger.warning(f"  - {warning}")
    
    # Log errors
    errors = validation_results.get('errors', [])
    if errors:
        logger.error(f"\n✗ Errors ({len(errors)}):")
        for error in errors[:20]:  # Show first 20 errors
            logger.error(f"  - {error}")
        if len(errors) > 20:
            logger.error(f"  ... and {len(errors) - 20} more errors")
    
    # Log overall result
    logger.info("\n" + "=" * 80)
    if validation_results.get('valid', False):
        logger.info("✓ VALIDATION PASSED")
    else:
        logger.error("✗ VALIDATION FAILED")
    logger.info("=" * 80)


def main():
    """
    Main prediction pipeline.
    
    Implements the complete prediction workflow:
    1. Parse command-line arguments
    2. Load test data
    3. Initialize preprocessor (without augmentation)
    4. Load trained model
    5. Generate predictions
    6. Format and save predictions as JSON
    7. Validate output format
    8. Log prediction statistics
    """
    args = parse_arguments()
    
    logger.info("=" * 80)
    logger.info("DEEPFAKE DETECTION MODEL - PREDICTION PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Configuration:")
    logger.info(f"  Model path: {args.model_path}")
    logger.info(f"  Data directory: {args.data_dir}")
    logger.info(f"  Output path: {args.output_path}")
    logger.info(f"  Batch size: {args.batch_size}")
    logger.info(f"  Target size: {args.target_size[0]}x{args.target_size[1]}")
    logger.info(f"  Expected count: {args.expected_count}")
    logger.info("=" * 80)
    
    # Handle validate-only mode
    if args.validate_only:
        logger.info("\nRunning in VALIDATE-ONLY mode")
        logger.info("Validating existing predictions file without generating new predictions")
        
        if not os.path.exists(args.output_path):
            logger.error(f"Predictions file not found: {args.output_path}")
            sys.exit(1)
        
        try:
            with open(args.output_path, 'r') as f:
                predictions = json.load(f)
            
            validation_results = validate_predictions_comprehensive(
                predictions=predictions,
                expected_count=args.expected_count
            )
            
            log_validation_results(validation_results)
            
            if not validation_results['valid']:
                logger.error("\nValidation failed!")
                sys.exit(1)
            else:
                logger.info("\nValidation passed!")
                sys.exit(0)
                
        except Exception as e:
            logger.error(f"Error during validation: {e}")
            import traceback
            logger.error(traceback.format_exc())
            sys.exit(1)
    
    # Validate model file exists
    if not os.path.exists(args.model_path):
        logger.error(f"\n✗ Model file not found: {args.model_path}")
        logger.error("Please provide a valid model path using --model-path argument")
        sys.exit(1)
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(args.output_path)
    if output_dir and not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir, exist_ok=True)
            logger.info(f"✓ Created output directory: {output_dir}")
        except Exception as e:
            logger.error(f"✗ Failed to create output directory: {e}")
            sys.exit(1)
    
    try:
        # Step 1: Initialize DataLoader and load test data
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: Loading Test Data")
        logger.info("=" * 80)
        
        from src.data_loader import DataLoader
        
        try:
            data_loader = DataLoader(data_dir=args.data_dir)
            test_images, test_paths = data_loader.load_test_data()
        except FileNotFoundError as e:
            logger.error(f"✗ Data directory not found: {e}")
            logger.error(f"Please ensure the dataset directory exists at: {args.data_dir}")
            sys.exit(1)
        except Exception as e:
            logger.error(f"✗ Error loading test data: {e}")
            raise
        
        # Verify test images were loaded
        if not test_images:
            logger.error("✗ No test images loaded!")
            logger.error(f"Please check that test images exist in: {args.data_dir}/test/")
            sys.exit(1)
        
        logger.info(f"✓ Loaded {len(test_images)} test images")
        
        # Check if count matches expected
        if len(test_images) != args.expected_count:
            logger.warning(
                f"⚠ Expected {args.expected_count} test images, but loaded {len(test_images)}"
            )
            logger.warning("Continuing with loaded images...")
        
        # Step 2: Initialize ImagePreprocessor without augmentation
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: Initializing Preprocessor")
        logger.info("=" * 80)
        
        from src.preprocessor import ImagePreprocessor
        
        target_size = tuple(args.target_size)
        preprocessor = ImagePreprocessor(
            target_size=target_size,
            augment=False  # No augmentation for inference
        )
        logger.info(f"✓ Preprocessor initialized")
        logger.info(f"  Target size: {target_size}")
        logger.info(f"  Augmentation: Disabled (inference mode)")
        
        # Step 3: Load trained model and initialize InferenceEngine
        logger.info("\n" + "=" * 80)
        logger.info("STEP 3: Loading Model and Initializing Inference Engine")
        logger.info("=" * 80)
        
        from src.inference import InferenceEngine
        
        try:
            inference_engine = InferenceEngine(
                model_path=args.model_path,
                preprocessor=preprocessor,
                batch_size=args.batch_size
            )
            logger.info(f"✓ Model loaded successfully")
            logger.info(f"  Batch size: {args.batch_size}")
        except FileNotFoundError as e:
            logger.error(f"✗ Model file not found: {e}")
            sys.exit(1)
        except Exception as e:
            logger.error(f"✗ Error loading model: {e}")
            raise
        
        # Step 4: Generate predictions for all test images
        logger.info("\n" + "=" * 80)
        logger.info("STEP 4: Generating Predictions")
        logger.info("=" * 80)
        
        try:
            predictions = inference_engine.predict_test_set(
                test_images=test_images,
                start_index=1
            )
            logger.info(f"✓ Generated {len(predictions)} predictions")
        except Exception as e:
            logger.error(f"✗ Error generating predictions: {e}")
            logger.error("This could be due to:")
            logger.error("  - Model incompatibility with input images")
            logger.error("  - Insufficient memory")
            logger.error("  - Corrupted model file")
            raise
        
        # Step 5: Validate predictions before saving
        logger.info("\n" + "=" * 80)
        logger.info("STEP 5: Validating Predictions")
        logger.info("=" * 80)
        
        validation_results = validate_predictions_comprehensive(
            predictions=predictions,
            expected_count=len(test_images)
        )
        
        log_validation_results(validation_results)
        
        if not validation_results['valid']:
            logger.error("\n✗ Prediction validation failed!")
            logger.error("Predictions contain errors and will not be saved.")
            sys.exit(1)
        
        logger.info("\n✓ Predictions validated successfully")
        
        # Step 6: Save predictions as JSON
        logger.info("\n" + "=" * 80)
        logger.info("STEP 6: Saving Predictions")
        logger.info("=" * 80)
        
        try:
            inference_engine.save_predictions(
                predictions=predictions,
                output_path=args.output_path
            )
            logger.info(f"✓ Predictions saved to: {args.output_path}")
        except Exception as e:
            logger.error(f"✗ Error saving predictions: {e}")
            raise
        
        # Step 7: Validate output file format
        logger.info("\n" + "=" * 80)
        logger.info("STEP 7: Validating Output File")
        logger.info("=" * 80)
        
        try:
            is_valid = inference_engine.validate_output_format(
                output_path=args.output_path,
                expected_count=len(test_images)
            )
            
            if not is_valid:
                logger.error("✗ Output file validation failed!")
                sys.exit(1)
            
            logger.info("✓ Output file validated successfully")
        except Exception as e:
            logger.error(f"✗ Error validating output file: {e}")
            raise
        
        # Step 8: Display final statistics
        logger.info("\n" + "=" * 80)
        logger.info("PREDICTION STATISTICS")
        logger.info("=" * 80)
        
        stats = validation_results['statistics']
        logger.info(f"Total predictions: {stats['total_predictions']}")
        logger.info(f"Unique indices: {stats['unique_indices']}")
        logger.info(f"Index range: {stats['index_range']['min']} to {stats['index_range']['max']}")
        logger.info(f"\nPrediction distribution:")
        logger.info(f"  Fake: {stats['fake_count']} ({stats['fake_percentage']:.1f}%)")
        logger.info(f"  Real: {stats['real_count']} ({stats['real_percentage']:.1f}%)")
        
        # Success message
        logger.info("\n" + "=" * 80)
        logger.info("✓ PREDICTION PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info(f"Output file: {args.output_path}")
        logger.info(f"Log file: prediction.log")
        logger.info("\nYou can now submit the predictions file for evaluation.")
        
    except KeyboardInterrupt:
        logger.warning("\n\n✗ Prediction pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n{'=' * 80}")
        logger.error(f"✗ PREDICTION PIPELINE FAILED!")
        logger.error(f"{'=' * 80}")
        logger.error(f"Error: {e}")
        logger.error("\nFull traceback:")
        import traceback
        logger.error(traceback.format_exc())
        logger.error("\nPlease check the error message above and:")
        logger.error("  1. Verify the model file exists and is valid")
        logger.error("  2. Ensure test images are in the correct directory")
        logger.error("  3. Check that you have sufficient memory")
        logger.error("  4. Review the prediction.log file for more details")
        sys.exit(1)


if __name__ == '__main__':
    main()
