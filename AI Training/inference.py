"""
Inference Script cho Multi-Task U-Net

Chạy inference trên:
- Single image
- Batch of images
- Test dataset

Hỗ trợ:
- Test-Time Augmentation (TTA)
- Visualization
- Metrics computation
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse
import yaml
from tqdm import tqdm

from model_architecture import create_model
from dataset import OCTMultiTaskDataset, get_validation_augmentation
from metrics import MultiTaskMetrics, plot_confusion_matrix


class Inferencer:
    """
    Inference class cho Multi-Task U-Net
    """
    
    def __init__(self,
                 model_path: str,
                 config_path: str,
                 device: str = 'cuda',
                 use_tta: bool = False):
        """
        Args:
            model_path: Path to trained model checkpoint
            config_path: Path to config file
            device: 'cuda' or 'cpu'
            use_tta: Use Test-Time Augmentation
        """
        self.device = device
        self.use_tta = use_tta
        
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Create model
        self.model = create_model(self.config['model'])
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        print(f"✓ Model loaded from {model_path}")
        print(f"  Epoch: {checkpoint['epoch']}")
        if 'metrics' in checkpoint:
            print(f"  Dice: {checkpoint['metrics'].get('dice', 'N/A'):.4f}")
            print(f"  Accuracy: {checkpoint['metrics'].get('accuracy', 'N/A'):.4f}")
        
        # Class names
        self.class_names = self.config['data'].get('class_names', ['NORMAL', 'AMD', 'DME'])
    
    @torch.no_grad()
    def predict_single(self,
                      image: np.ndarray,
                      return_probs: bool = False) -> Dict:
        """
        Predict on single image
        
        Args:
            image: Input image (H, W) or (H, W, 1)
            return_probs: Return probabilities instead of hard predictions
        
        Returns:
            Dictionary with predictions
        """
        # Preprocess
        if image.ndim == 3:
            image = image[:, :, 0]
        
        # Normalize
        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0
        
        # To tensor
        image_tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)
        
        # Predict
        if self.use_tta:
            outputs = self._predict_tta(image_tensor)
        else:
            outputs = self.model(image_tensor)
        
        # Process outputs
        seg_output = outputs['seg_output']
        cls_output = outputs['cls_output']
        
        # Segmentation
        if return_probs:
            seg_probs = F.softmax(seg_output, dim=1).cpu().numpy()[0]
            seg_mask = seg_probs
        else:
            seg_mask = torch.argmax(seg_output, dim=1).cpu().numpy()[0]
        
        # Classification
        cls_probs = F.softmax(cls_output, dim=1).cpu().numpy()[0]
        cls_pred = np.argmax(cls_probs)
        
        return {
            'seg_mask': seg_mask,
            'seg_probs': seg_probs if return_probs else None,
            'cls_pred': cls_pred,
            'cls_probs': cls_probs,
            'cls_name': self.class_names[cls_pred]
        }
    
    def _predict_tta(self, image: torch.Tensor) -> Dict:
        """
        Test-Time Augmentation
        Apply multiple augmentations and average predictions
        
        Args:
            image: Input tensor (B, C, H, W)
        
        Returns:
            Averaged outputs
        """
        # Original
        outputs = self.model(image)
        seg_output = outputs['seg_output']
        cls_output = outputs['cls_output']
        
        # Horizontal flip
        image_hflip = torch.flip(image, dims=[3])
        outputs_hflip = self.model(image_hflip)
        seg_output_hflip = torch.flip(outputs_hflip['seg_output'], dims=[3])
        cls_output_hflip = outputs_hflip['cls_output']
        
        # Vertical flip
        image_vflip = torch.flip(image, dims=[2])
        outputs_vflip = self.model(image_vflip)
        seg_output_vflip = torch.flip(outputs_vflip['seg_output'], dims=[2])
        cls_output_vflip = outputs_vflip['cls_output']
        
        # Average
        seg_output_avg = (seg_output + seg_output_hflip + seg_output_vflip) / 3
        cls_output_avg = (cls_output + cls_output_hflip + cls_output_vflip) / 3
        
        return {
            'seg_output': seg_output_avg,
            'cls_output': cls_output_avg
        }
    
    @torch.no_grad()
    def evaluate_dataset(self,
                        metadata_path: str,
                        batch_size: int = 16) -> Dict:
        """
        Evaluate on entire dataset
        
        Args:
            metadata_path: Path to test metadata
            batch_size: Batch size
        
        Returns:
            Evaluation metrics
        """
        # Create dataset
        dataset = OCTMultiTaskDataset(
            metadata_path=metadata_path,
            augmentation=get_validation_augmentation()
        )
        
        # Create dataloader
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        # Metrics
        metrics = MultiTaskMetrics(
            num_classes=self.config['model']['num_classes'],
            num_seg_classes=self.config['model']['num_seg_classes'],
            class_names=self.class_names
        )
        
        # Evaluate
        print(f"\nEvaluating on {len(dataset)} samples...")
        
        for batch in tqdm(loader):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            labels = batch['label'].to(self.device)
            has_mask = batch['has_mask'].to(self.device)
            
            # Predict
            if self.use_tta:
                outputs = self._predict_tta(images)
            else:
                outputs = self.model(images)
            
            # Update metrics
            metrics.update(
                seg_pred=outputs['seg_output'],
                seg_target=masks,
                cls_pred=outputs['cls_output'],
                cls_target=labels,
                has_mask=has_mask
            )
        
        # Compute results
        results = metrics.compute()
        
        # Print
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        metrics.print_results()
        
        return results


def visualize_prediction(image: np.ndarray,
                        prediction: Dict,
                        gt_mask: Optional[np.ndarray] = None,
                        gt_label: Optional[int] = None,
                        class_names: Optional[List[str]] = None,
                        save_path: Optional[str] = None):
    """
    Visualize prediction results
    
    Args:
        image: Original image (H, W)
        prediction: Prediction dictionary from predict_single()
        gt_mask: Ground truth mask (optional)
        gt_label: Ground truth label (optional)
        class_names: List of class names
        save_path: Path to save figure
    """
    class_names = class_names or ['Class 0', 'Class 1', 'Class 2']
    
    # Setup figure
    n_cols = 3 if gt_mask is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5*n_cols, 5))
    
    if n_cols == 2:
        axes = [axes[0], axes[1]]
    
    # Original image
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Predicted mask overlay
    overlay = image.copy()
    if prediction['seg_mask'].ndim == 2:
        # Binary mask
        mask = prediction['seg_mask']
    else:
        # Probability map - take lesion class
        mask = prediction['seg_mask'][1] > 0.5
    
    # Create colored overlay
    overlay_rgb = np.stack([overlay] * 3, axis=-1)
    overlay_rgb[mask > 0.5, 0] = np.clip(overlay_rgb[mask > 0.5, 0] + 0.3, 0, 1)
    
    axes[1].imshow(overlay_rgb)
    pred_text = f"Predicted: {prediction['cls_name']}\n"
    pred_text += f"Confidence: {prediction['cls_probs'][prediction['cls_pred']]:.2%}"
    axes[1].set_title(pred_text)
    axes[1].axis('off')
    
    # Ground truth (if available)
    if gt_mask is not None:
        gt_overlay_rgb = np.stack([overlay] * 3, axis=-1)
        gt_overlay_rgb[gt_mask > 0, 1] = np.clip(gt_overlay_rgb[gt_mask > 0, 1] + 0.3, 0, 1)
        
        axes[2].imshow(gt_overlay_rgb)
        if gt_label is not None:
            gt_text = f"Ground Truth: {class_names[gt_label]}"
        else:
            gt_text = "Ground Truth Mask"
        axes[2].set_title(gt_text)
        axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    
    plt.show()


def main():
    """Main inference function"""
    parser = argparse.ArgumentParser(description='Multi-Task U-Net Inference')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--test_metadata', type=str, help='Path to test metadata')
    parser.add_argument('--output_dir', type=str, default='./inference_results', help='Output directory')
    parser.add_argument('--use_tta', action='store_true', help='Use test-time augmentation')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create inferencer
    inferencer = Inferencer(
        model_path=args.model,
        config_path=args.config,
        device=args.device,
        use_tta=args.use_tta
    )
    
    # Single image inference
    if args.image:
        print(f"\nPredicting on single image: {args.image}")
        
        # Load image
        image = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Error: Could not load image {args.image}")
            return
        
        # Predict
        prediction = inferencer.predict_single(image, return_probs=True)
        
        # Print results
        print(f"\nPrediction:")
        print(f"  Classification: {prediction['cls_name']}")
        print(f"  Confidence: {prediction['cls_probs'][prediction['cls_pred']]:.2%}")
        print(f"\nClass probabilities:")
        for i, (name, prob) in enumerate(zip(inferencer.class_names, prediction['cls_probs'])):
            print(f"  {name}: {prob:.2%}")
        
        # Visualize
        visualize_prediction(
            image,
            prediction,
            class_names=inferencer.class_names,
            save_path=str(output_dir / 'prediction.png')
        )
    
    # Dataset evaluation
    if args.test_metadata:
        results = inferencer.evaluate_dataset(
            metadata_path=args.test_metadata,
            batch_size=16
        )
        
        # Save results
        import json
        results_path = output_dir / 'evaluation_results.json'
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj
        
        results_json = convert_numpy(results)
        
        with open(results_path, 'w') as f:
            json.dump(results_json, f, indent=2)
        
        print(f"\n✓ Results saved to {results_path}")
        
        # Plot confusion matrix
        cm = results['classification']['confusion_matrix']
        plot_confusion_matrix(
            cm,
            inferencer.class_names,
            save_path=str(output_dir / 'test_confusion_matrix.png')
        )


if __name__ == "__main__":
    main()
