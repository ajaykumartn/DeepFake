"""
Evaluation module for deepfake detection system.
Implements ModelEvaluator for performance assessment and reporting.
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import tensorflow as tf
from tensorflow import keras

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    ModelEvaluator class for comprehensive performance assessment.
    
    Provides methods to calculate metrics, generate confusion matrices,
    identify misclassified samples, and create evaluation reports.
    """
    
    def __init__(self, model: keras.Model, class_names: List[str] = None):
        """
        Initialize ModelEvaluator with trained model.
        
        Args:
            model: Trained Keras model
            class_names: List of class names (default: ['fake', 'real'])
        """
        self.model = model
        self.class_names = class_names if class_names else ['fake', 'real']
        
        logger.info(f"ModelEvaluator initialized")
        logger.info(f"  Class names: {self.class_names}")
    
    def compute_metrics(self, 
                       y_true: np.ndarray, 
                       y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive classification metrics.
        
        Computes:
        - Overall accuracy
        - Precision (macro and per-class)
        - Recall (macro and per-class)
        - F1-score (macro and per-class)
        - Confusion matrix
        
        Args:
            y_true: True labels (N,) or (N, num_classes) for one-hot
            y_pred: Predicted labels (N,) or (N, num_classes) for one-hot
        
        Returns:
            Dictionary containing all computed metrics
        """
        logger.info("Computing evaluation metrics...")
        
        # Convert one-hot encoded labels to class indices if necessary
        if len(y_true.shape) > 1 and y_true.shape[1] > 1:
            y_true_classes = np.argmax(y_true, axis=1)
        else:
            y_true_classes = y_true.astype(int)
        
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred_classes = np.argmax(y_pred, axis=1)
        else:
            y_pred_classes = y_pred.astype(int)
        
        # Calculate overall metrics
        accuracy = accuracy_score(y_true_classes, y_pred_classes)
        precision_macro = precision_score(y_true_classes, y_pred_classes, average='macro', zero_division=0)
        recall_macro = recall_score(y_true_classes, y_pred_classes, average='macro', zero_division=0)
        f1_macro = f1_score(y_true_classes, y_pred_classes, average='macro', zero_division=0)
        
        # Calculate per-class metrics
        precision_per_class = precision_score(y_true_classes, y_pred_classes, average=None, zero_division=0)
        recall_per_class = recall_score(y_true_classes, y_pred_classes, average=None, zero_division=0)
        f1_per_class = f1_score(y_true_classes, y_pred_classes, average=None, zero_division=0)
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        
        # Calculate per-class accuracy from confusion matrix
        per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
        
        # Compile metrics dictionary
        metrics = {
            'accuracy': float(accuracy),
            'precision_macro': float(precision_macro),
            'recall_macro': float(recall_macro),
            'f1_macro': float(f1_macro),
            'confusion_matrix': cm.tolist(),
            'per_class_metrics': {}
        }
        
        # Add per-class metrics
        for i, class_name in enumerate(self.class_names):
            metrics['per_class_metrics'][class_name] = {
                'accuracy': float(per_class_accuracy[i]),
                'precision': float(precision_per_class[i]),
                'recall': float(recall_per_class[i]),
                'f1_score': float(f1_per_class[i])
            }
        
        # Log metrics
        logger.info("=" * 60)
        logger.info("EVALUATION METRICS")
        logger.info("=" * 60)
        logger.info(f"Overall Accuracy: {accuracy:.4f}")
        logger.info(f"Precision (macro): {precision_macro:.4f}")
        logger.info(f"Recall (macro): {recall_macro:.4f}")
        logger.info(f"F1-Score (macro): {f1_macro:.4f}")
        logger.info("")
        logger.info("Per-Class Metrics:")
        for class_name in self.class_names:
            class_metrics = metrics['per_class_metrics'][class_name]
            logger.info(f"  {class_name}:")
            logger.info(f"    Accuracy:  {class_metrics['accuracy']:.4f}")
            logger.info(f"    Precision: {class_metrics['precision']:.4f}")
            logger.info(f"    Recall:    {class_metrics['recall']:.4f}")
            logger.info(f"    F1-Score:  {class_metrics['f1_score']:.4f}")
        logger.info("=" * 60)
        
        return metrics

    def get_confusion_matrix(self,
                            y_true: np.ndarray,
                            y_pred: np.ndarray) -> np.ndarray:
        """
        Generate confusion matrix.
        
        Args:
            y_true: True labels (N,) or (N, num_classes) for one-hot
            y_pred: Predicted labels (N,) or (N, num_classes) for one-hot
        
        Returns:
            Confusion matrix as numpy array
        """
        # Convert one-hot encoded labels to class indices if necessary
        if len(y_true.shape) > 1 and y_true.shape[1] > 1:
            y_true_classes = np.argmax(y_true, axis=1)
        else:
            y_true_classes = y_true.astype(int)
        
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred_classes = np.argmax(y_pred, axis=1)
        else:
            y_pred_classes = y_pred.astype(int)
        
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        
        logger.info("Confusion Matrix:")
        logger.info(f"  True\\Pred  {self.class_names[0]:>8}  {self.class_names[1]:>8}")
        for i, class_name in enumerate(self.class_names):
            logger.info(f"  {class_name:>8}  {cm[i, 0]:>8}  {cm[i, 1]:>8}")
        
        return cm
    
    def calculate_per_class_accuracy(self,
                                    y_true: np.ndarray,
                                    y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate accuracy for each class separately.
        
        Args:
            y_true: True labels (N,) or (N, num_classes) for one-hot
            y_pred: Predicted labels (N,) or (N, num_classes) for one-hot
        
        Returns:
            Dictionary mapping class names to their accuracy
        """
        # Convert one-hot encoded labels to class indices if necessary
        if len(y_true.shape) > 1 and y_true.shape[1] > 1:
            y_true_classes = np.argmax(y_true, axis=1)
        else:
            y_true_classes = y_true.astype(int)
        
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred_classes = np.argmax(y_pred, axis=1)
        else:
            y_pred_classes = y_pred.astype(int)
        
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
        
        accuracy_dict = {}
        for i, class_name in enumerate(self.class_names):
            accuracy_dict[class_name] = float(per_class_accuracy[i])
        
        logger.info("Per-Class Accuracy:")
        for class_name, acc in accuracy_dict.items():
            logger.info(f"  {class_name}: {acc:.4f}")
        
        return accuracy_dict
    
    def identify_misclassified_samples(self,
                                      X: np.ndarray,
                                      y_true: np.ndarray,
                                      y_pred: np.ndarray,
                                      file_paths: Optional[List[str]] = None) -> Dict[str, List]:
        """
        Identify and analyze misclassified samples.
        
        Args:
            X: Input images (N, H, W, C)
            y_true: True labels (N,) or (N, num_classes) for one-hot
            y_pred: Predicted labels (N,) or (N, num_classes) for one-hot
            file_paths: Optional list of file paths corresponding to samples
        
        Returns:
            Dictionary containing misclassified sample information:
            - 'indices': List of misclassified sample indices
            - 'true_labels': List of true class names
            - 'pred_labels': List of predicted class names
            - 'file_paths': List of file paths (if provided)
            - 'count': Total number of misclassified samples
            - 'percentage': Percentage of misclassified samples
        """
        logger.info("Identifying misclassified samples...")
        
        # Convert one-hot encoded labels to class indices if necessary
        if len(y_true.shape) > 1 and y_true.shape[1] > 1:
            y_true_classes = np.argmax(y_true, axis=1)
        else:
            y_true_classes = y_true.astype(int)
        
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred_classes = np.argmax(y_pred, axis=1)
        else:
            y_pred_classes = y_pred.astype(int)
        
        # Find misclassified indices
        misclassified_mask = y_true_classes != y_pred_classes
        misclassified_indices = np.where(misclassified_mask)[0].tolist()
        
        # Get true and predicted labels for misclassified samples
        true_labels = [self.class_names[y_true_classes[i]] for i in misclassified_indices]
        pred_labels = [self.class_names[y_pred_classes[i]] for i in misclassified_indices]
        
        # Get file paths if provided
        misclassified_paths = []
        if file_paths is not None:
            misclassified_paths = [file_paths[i] for i in misclassified_indices]
        
        # Calculate statistics
        total_samples = len(y_true_classes)
        misclassified_count = len(misclassified_indices)
        misclassified_percentage = (misclassified_count / total_samples) * 100 if total_samples > 0 else 0
        
        misclassified_info = {
            'indices': misclassified_indices,
            'true_labels': true_labels,
            'pred_labels': pred_labels,
            'file_paths': misclassified_paths,
            'count': misclassified_count,
            'percentage': float(misclassified_percentage)
        }
        
        logger.info(f"Misclassified samples: {misclassified_count} / {total_samples} ({misclassified_percentage:.2f}%)")
        
        # Log breakdown by class
        for class_idx, class_name in enumerate(self.class_names):
            class_mask = y_true_classes == class_idx
            class_misclassified = np.sum(misclassified_mask & class_mask)
            class_total = np.sum(class_mask)
            class_percentage = (class_misclassified / class_total) * 100 if class_total > 0 else 0
            logger.info(f"  {class_name}: {class_misclassified} / {class_total} ({class_percentage:.2f}%)")
        
        return misclassified_info
    
    def evaluate_model(self,
                      X: np.ndarray,
                      y_true: np.ndarray,
                      batch_size: int = 32,
                      file_paths: Optional[List[str]] = None) -> Dict:
        """
        Comprehensive model evaluation with all metrics.
        
        Args:
            X: Input images (N, H, W, C)
            y_true: True labels (N,) or (N, num_classes) for one-hot
            batch_size: Batch size for prediction
            file_paths: Optional list of file paths
        
        Returns:
            Dictionary containing all evaluation results
        """
        logger.info("=" * 60)
        logger.info("COMPREHENSIVE MODEL EVALUATION")
        logger.info("=" * 60)
        
        # Generate predictions
        logger.info(f"Generating predictions for {len(X)} samples...")
        y_pred = self.model.predict(X, batch_size=batch_size, verbose=0)
        
        # Compute all metrics
        metrics = self.compute_metrics(y_true, y_pred)
        
        # Get confusion matrix
        cm = self.get_confusion_matrix(y_true, y_pred)
        
        # Calculate per-class accuracy
        per_class_acc = self.calculate_per_class_accuracy(y_true, y_pred)
        
        # Identify misclassified samples
        misclassified = self.identify_misclassified_samples(X, y_true, y_pred, file_paths)
        
        # Compile comprehensive results
        evaluation_results = {
            'metrics': metrics,
            'confusion_matrix': cm.tolist(),
            'per_class_accuracy': per_class_acc,
            'misclassified_samples': misclassified
        }
        
        logger.info("=" * 60)
        logger.info("EVALUATION COMPLETE")
        logger.info("=" * 60)
        
        return evaluation_results

    def generate_classification_report(self,
                                       y_true: np.ndarray,
                                       y_pred: np.ndarray,
                                       save_path: Optional[str] = None) -> str:
        """
        Generate detailed classification report with all metrics.
        
        Args:
            y_true: True labels (N,) or (N, num_classes) for one-hot
            y_pred: Predicted labels (N,) or (N, num_classes) for one-hot
            save_path: Optional path to save report as text file
        
        Returns:
            Classification report as string
        """
        logger.info("Generating classification report...")
        
        # Convert one-hot encoded labels to class indices if necessary
        if len(y_true.shape) > 1 and y_true.shape[1] > 1:
            y_true_classes = np.argmax(y_true, axis=1)
        else:
            y_true_classes = y_true.astype(int)
        
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred_classes = np.argmax(y_pred, axis=1)
        else:
            y_pred_classes = y_pred.astype(int)
        
        # Generate classification report
        report = classification_report(
            y_true_classes,
            y_pred_classes,
            target_names=self.class_names,
            digits=4
        )
        
        logger.info("\nClassification Report:")
        logger.info("\n" + report)
        
        # Save to file if path provided
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(save_path, 'w') as f:
                f.write("CLASSIFICATION REPORT\n")
                f.write("=" * 60 + "\n\n")
                f.write(report)
            
            logger.info(f"Classification report saved to {save_path}")
        
        return report
    
    def plot_confusion_matrix(self,
                             y_true: np.ndarray,
                             y_pred: np.ndarray,
                             save_path: Optional[str] = None,
                             figsize: Tuple[int, int] = (8, 6),
                             cmap: str = 'Blues') -> plt.Figure:
        """
        Create and save confusion matrix heatmap visualization.
        
        Args:
            y_true: True labels (N,) or (N, num_classes) for one-hot
            y_pred: Predicted labels (N,) or (N, num_classes) for one-hot
            save_path: Optional path to save figure
            figsize: Figure size (width, height)
            cmap: Colormap for heatmap
        
        Returns:
            Matplotlib figure object
        """
        logger.info("Creating confusion matrix visualization...")
        
        # Convert one-hot encoded labels to class indices if necessary
        if len(y_true.shape) > 1 and y_true.shape[1] > 1:
            y_true_classes = np.argmax(y_true, axis=1)
        else:
            y_true_classes = y_true.astype(int)
        
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            y_pred_classes = np.argmax(y_pred, axis=1)
        else:
            y_pred_classes = y_pred.astype(int)
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Create heatmap
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap=cmap,
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar=True,
            square=True,
            ax=ax
        )
        
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold', pad=20)
        
        # Add accuracy text
        accuracy = accuracy_score(y_true_classes, y_pred_classes)
        plt.text(
            0.5, -0.15,
            f'Overall Accuracy: {accuracy:.4f}',
            ha='center',
            transform=ax.transAxes,
            fontsize=11,
            fontweight='bold'
        )
        
        plt.tight_layout()
        
        # Save figure if path provided
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        return fig
    
    def plot_training_history(self,
                             history: Dict,
                             save_path: Optional[str] = None,
                             figsize: Tuple[int, int] = (14, 5)) -> plt.Figure:
        """
        Plot training history (loss and accuracy curves).
        
        Args:
            history: Training history dictionary (from model.fit() or loaded from file)
            save_path: Optional path to save figure
            figsize: Figure size (width, height)
        
        Returns:
            Matplotlib figure object
        """
        logger.info("Creating training history visualization...")
        
        # Create figure with subplots
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Plot loss
        ax1 = axes[0]
        if 'loss' in history:
            epochs = range(1, len(history['loss']) + 1)
            ax1.plot(epochs, history['loss'], 'b-', label='Training Loss', linewidth=2)
            if 'val_loss' in history:
                ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
            
            ax1.set_xlabel('Epoch', fontsize=11, fontweight='bold')
            ax1.set_ylabel('Loss', fontsize=11, fontweight='bold')
            ax1.set_title('Model Loss', fontsize=13, fontweight='bold')
            ax1.legend(loc='upper right', fontsize=10)
            ax1.grid(True, alpha=0.3)
        
        # Plot accuracy
        ax2 = axes[1]
        if 'accuracy' in history:
            epochs = range(1, len(history['accuracy']) + 1)
            ax2.plot(epochs, history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
            if 'val_accuracy' in history:
                ax2.plot(epochs, history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
            
            ax2.set_xlabel('Epoch', fontsize=11, fontweight='bold')
            ax2.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
            ax2.set_title('Model Accuracy', fontsize=13, fontweight='bold')
            ax2.legend(loc='lower right', fontsize=10)
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure if path provided
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved to {save_path}")
        
        return fig
    
    def save_evaluation_results(self,
                               evaluation_results: Dict,
                               save_path: str):
        """
        Save evaluation results to JSON file.
        
        Args:
            evaluation_results: Dictionary containing evaluation results
            save_path: Path to save JSON file
        """
        logger.info(f"Saving evaluation results to {save_path}...")
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        results_serializable = self._make_json_serializable(evaluation_results)
        
        with open(save_path, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        
        logger.info(f"Evaluation results saved to {save_path}")
    
    def _make_json_serializable(self, obj):
        """
        Recursively convert numpy arrays and other non-serializable objects to JSON-compatible types.
        
        Args:
            obj: Object to convert
        
        Returns:
            JSON-serializable object
        """
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: self._make_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        else:
            return obj
    
    def generate_comprehensive_report(self,
                                     X: np.ndarray,
                                     y_true: np.ndarray,
                                     history: Optional[Dict] = None,
                                     output_dir: str = 'outputs',
                                     batch_size: int = 32,
                                     file_paths: Optional[List[str]] = None):
        """
        Generate comprehensive evaluation report with all visualizations and metrics.
        
        Creates:
        - Classification report (text file)
        - Confusion matrix (PNG)
        - Training history plot (PNG, if history provided)
        - Evaluation results (JSON)
        
        Args:
            X: Input images (N, H, W, C)
            y_true: True labels (N,) or (N, num_classes) for one-hot
            history: Optional training history dictionary
            output_dir: Directory to save all outputs
            batch_size: Batch size for prediction
            file_paths: Optional list of file paths
        """
        logger.info("=" * 60)
        logger.info("GENERATING COMPREHENSIVE EVALUATION REPORT")
        logger.info("=" * 60)
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Perform comprehensive evaluation
        evaluation_results = self.evaluate_model(X, y_true, batch_size, file_paths)
        
        # Generate predictions for visualizations
        y_pred = self.model.predict(X, batch_size=batch_size, verbose=0)
        
        # 1. Generate and save classification report
        report_path = output_dir / 'classification_report.txt'
        self.generate_classification_report(y_true, y_pred, save_path=str(report_path))
        
        # 2. Create and save confusion matrix
        cm_path = output_dir / 'confusion_matrix.png'
        self.plot_confusion_matrix(y_true, y_pred, save_path=str(cm_path))
        plt.close()  # Close figure to free memory
        
        # 3. Create and save training history plot (if provided)
        if history is not None:
            history_path = output_dir / 'training_history.png'
            self.plot_training_history(history, save_path=str(history_path))
            plt.close()  # Close figure to free memory
        
        # 4. Save evaluation results as JSON
        results_path = output_dir / 'evaluation_results.json'
        self.save_evaluation_results(evaluation_results, save_path=str(results_path))
        
        logger.info("=" * 60)
        logger.info("COMPREHENSIVE REPORT GENERATED")
        logger.info("=" * 60)
        logger.info(f"Output directory: {output_dir}")
        logger.info(f"  - Classification report: {report_path.name}")
        logger.info(f"  - Confusion matrix: {cm_path.name}")
        if history is not None:
            logger.info(f"  - Training history: {history_path.name}")
        logger.info(f"  - Evaluation results: {results_path.name}")
        logger.info("=" * 60)
        
        return evaluation_results


# Utility function for quick evaluation
def evaluate_model(model: keras.Model,
                  X: np.ndarray,
                  y_true: np.ndarray,
                  class_names: List[str] = None,
                  output_dir: str = 'outputs',
                  history: Optional[Dict] = None,
                  batch_size: int = 32) -> Dict:
    """
    Utility function to quickly evaluate a model and generate comprehensive report.
    
    Args:
        model: Trained Keras model
        X: Input images
        y_true: True labels
        class_names: List of class names
        output_dir: Directory to save outputs
        history: Optional training history
        batch_size: Batch size for prediction
    
    Returns:
        Dictionary containing evaluation results
    """
    evaluator = ModelEvaluator(model=model, class_names=class_names)
    
    evaluation_results = evaluator.generate_comprehensive_report(
        X=X,
        y_true=y_true,
        history=history,
        output_dir=output_dir,
        batch_size=batch_size
    )
    
    return evaluation_results
