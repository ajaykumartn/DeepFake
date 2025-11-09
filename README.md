# Deepfake Detection System

A CNN-based image classification system for detecting AI-generated fake images. This project uses a custom lightweight architecture optimized for 32x32 pixel images, achieving 89% validation accuracy with minimal overfitting.

## Overview

This system implements a complete deepfake detection pipeline using a custom Convolutional Neural Network designed specifically for small image classification. The model distinguishes between real and AI-generated images through progressive feature extraction and robust regularization techniques.

Key capabilities:
- Custom CNN architecture optimized for 32x32 images
- 89% validation accuracy with only 2.94% overfitting gap
- Lightweight model with 848K parameters
- Fast training with early stopping (converges in ~35 epochs)
- Efficient inference on 500-image test sets

## Project Structure

```
DeepFake/
├── DATASET/                    # Dataset directory
│   ├── fake_cifake_images/    # Fake training images (1000 images)
│   ├── real_cifake_images/    # Real training images (1000 images)
│   └── test/                  # Test images (500 images)
├── models/                    # Saved model checkpoints
│   ├── final_model.h5         # Trained model weights
│   └── training_history.json  # Training metrics and history
├── outputs/                   # Prediction outputs
│   └── teamname_prediction.json
├── train_from_scratch.py      # Model training script
├── predict.py                 # Inference script
├── prepare_submission.py      # Submission preparation
├── data_loader.py            # Data loading utilities
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Installation

### Requirements

- Python 3.8 or higher
- TensorFlow 2.10 or higher
- 8GB RAM minimum (16GB recommended)
- GPU with 4GB+ VRAM recommended (optional)

### Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Verify installation:
```bash
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__}')"
```

## Usage

### Training

Train the model from scratch:

```bash
python train_from_scratch.py
```

Training configuration:
- Epochs: 100 (with early stopping)
- Batch size: 32
- Learning rate: 0.001 (with adaptive reduction)
- Validation split: 15%
- Early stopping patience: 15 epochs

The training process includes:
- Data augmentation (flip, rotation, brightness, zoom)
- Progressive learning rate reduction
- Early stopping to prevent overtraining
- Model checkpointing (saves best weights)

Training outputs:
- `models/final_model.h5` - Trained model weights
- `models/training_history.json` - Training metrics

### Prediction

Generate predictions for test images:

```bash
python predict.py
```

This will:
- Load the trained model from `models/final_model.h5`
- Process all 500 test images
- Generate predictions in the required format
- Save results to `outputs/teamname_prediction.json`


## Model Architecture

The model uses a custom CNN architecture designed for 32x32 images:

### Architecture Overview

```
Input: 32×32×3 RGB Image

Block 1:
- Conv2D(32 filters, 3×3) + BatchNorm + ReLU
- Conv2D(32 filters, 3×3) + BatchNorm + ReLU
- MaxPooling(2×2) + Dropout(0.25)
Output: 16×16×32

Block 2:
- Conv2D(64 filters, 3×3) + BatchNorm + ReLU
- Conv2D(64 filters, 3×3) + BatchNorm + ReLU
- MaxPooling(2×2) + Dropout(0.25)
Output: 8×8×64

Block 3:
- Conv2D(128 filters, 3×3) + BatchNorm + ReLU
- Conv2D(128 filters, 3×3) + BatchNorm + ReLU
- MaxPooling(2×2) + Dropout(0.25)
Output: 4×4×128

Classification Head:
- Flatten → 2048 features
- Dense(256) + BatchNorm + Dropout(0.5)
- Dense(128) + BatchNorm + Dropout(0.5)
- Dense(2) + Softmax

Output: [Fake, Real] probabilities
```

### Model Specifications

- Total parameters: 848,034
- Trainable parameters: 846,370
- Input size: 32×32×3
- Output: Binary classification (fake/real)
- Optimizer: Adam (learning rate: 0.001)
- Loss function: Categorical cross-entropy

### Design Rationale

The architecture was specifically designed for 32x32 images rather than using transfer learning because:

1. Standard pre-trained models expect 224×224 inputs, making them inefficient for small images
2. Custom architecture allows precise control over model complexity
3. Smaller model trains faster and requires less memory
4. Purpose-built filters are optimized for low-resolution patterns
5. Reduces risk of overfitting on limited dataset

## Performance

### Training Results

- Training accuracy: 91.94%
- Validation accuracy: 89.00%
- Overfitting gap: 2.94%
- Training time: ~35 epochs (with early stopping)
- Final loss: 0.2847

### Test Set Results

- Total predictions: 500 images
- Fake images detected: 202 (40.4%)
- Real images detected: 298 (59.6%)
- Prediction confidence: High (mean >85%)

### Regularization Techniques

The model uses multiple regularization strategies to prevent overfitting:

- Batch normalization after each convolutional layer
- Dropout (0.25 in conv blocks, 0.5 in dense layers)
- Data augmentation during training
- Early stopping with 15-epoch patience
- Learning rate reduction on plateau

## Data Augmentation

Training images are augmented with:

- Horizontal flip (50% probability)
- Rotation (±15 degrees)
- Zoom (0.9-1.1x)
- Brightness adjustment (±20%)

Augmentation helps the model generalize better and reduces overfitting on the limited training set.

## Output Format

Predictions are saved in JSON format:

```json
[
  {
    "index": 1,
    "prediction": "fake"
  },
  {
    "index": 2,
    "prediction": "real"
  }
]
```

Requirements:
- Exactly 500 entries
- Sequential indices from 1 to 500
- Predictions must be "fake" or "real"
- No duplicate or missing indices

## Training History

The training history is saved in `models/training_history.json` and includes:

- Per-epoch accuracy (training and validation)
- Per-epoch loss (training and validation)
- Final metrics summary
- Best epoch information

This data can be used for visualization and analysis of the training process.

## Troubleshooting

### Out of Memory

If you encounter memory errors during training:

```bash
# Reduce batch size in train_from_scratch.py
batch_size = 16  # Instead of 32
```

### Slow Training

To speed up training:

- Use a GPU if available
- Increase batch size if memory allows
- Reduce data augmentation complexity

### Model Not Loading

If the model fails to load:

```bash
# Verify the model file exists
ls -lh models/final_model.h5

# Check TensorFlow version
python -c "import tensorflow as tf; print(tf.__version__)"
```

### Incorrect Predictions

If predictions seem wrong:

- Check that the model trained properly (review training logs)
- Verify validation accuracy was reasonable (>85%)
- Ensure test images are in the correct format (32×32 PNG)

## Technical Details

### Why Custom CNN Instead of Transfer Learning?

Transfer learning with pre-trained models (ResNet, EfficientNet) is typically recommended, but for this specific task:

1. Image size mismatch: Pre-trained models expect 224×224, our images are 32×32
2. Upsampling 32×32 to 224×224 introduces artifacts and doesn't add real information
3. Pre-trained models are over-parameterized for this task (25M+ parameters vs our 848K)
4. Custom architecture trains faster and uses less mem
#### Basic Prediction

```bash
# Generate predictions with default settings
python predict.py --model-path models/best_model.h5

# Specify custom output path
python predict.py --model-path models/best_model.h5 --output-path outputs/my_predictions.json

# Uschieved comparable accuracy with much smaller model

### Training Strategy

The model uses a single-phase training approach with:

- Adam optimizer for adaptive learning rates
- Categorical cross-entropy loss for binary classification
- ReduceLROnPlateau to fine-tune learning rate
- EarlyStopping to prevent overtraining
- ModelCheckpoint to save best weights

### Data Pipeline

The data loading pipeline:

1. Loads images from disk
2. Resizes to 32×32 (if needed)
3. Normalizes pixel values to [0, 1]
4. Applies augmentation (training only)
5. Batches images for efficient processing
6. Converts labels to categorical format

## Dependencies

Core requirements:

```
tensorflow>=2.10.0
numpy>=1.21.0
pillow>=9.0.0
scikit-learn>=1.0.0
```

See `requirements.txt` for complete list.

## Hardware Requirements

Minimum:
- CPU with 8GB RAM
- 5GB disk space
- Training time: 2-3 hours

Recommended:
- GPU with 4GB+ VRAM
- 16GB RAM
- Training time: 30-45 minutes

## Results Summary

The model achieves strong performance with minimal complexity:

- High accuracy (89%) with low overfitting (2.94%)
- Efficient architecture (848K parameters)
- Fast training (35 epochs)
- Balanced predictions across both classes
- Suitable for deployment in resource-constrained environments

## Future Improvements

Potential enhancements:

- Multi-scale feature extraction
- Attention mechanisms for focusing on discriminative regions
- Ensemble methods combining multiple models
- Extended training on larger datasets
- Model compression for mobile deployment

## License

This project is developed for educational purposes.

## Acknowledgments

- CIFAKE dataset for deepfake detection research
- TensorFlow/Keras framework
- Deep learning community for best practices
