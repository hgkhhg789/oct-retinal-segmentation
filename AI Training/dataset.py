"""
PyTorch Dataset cho Multi-Task Learning

Load data từ processed metadata và apply augmentation
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import json
from pathlib import Path
from typing import Dict, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2


class OCTMultiTaskDataset(Dataset):
    """
    Dataset cho Multi-Task Learning (Segmentation + Classification)
    """
    
    def __init__(self,
                 metadata_path: str,
                 augmentation: Optional[A.Compose] = None,
                 preprocessing: Optional[A.Compose] = None):
        """
        Args:
            metadata_path: Path to metadata JSON file
            augmentation: Augmentation pipeline
            preprocessing: Preprocessing pipeline
        """
        with open(metadata_path, 'r') as f:
            self.samples = json.load(f)
        
        self.augmentation = augmentation
        self.preprocessing = preprocessing
        
        print(f"Loaded {len(self.samples)} samples from {metadata_path}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get one sample
        
        Returns:
            Dictionary with:
            - image: (1, H, W)
            - mask: (H, W)
            - label: scalar
            - has_mask: bool
        """
        sample = self.samples[idx]
        
        # Load image
        image = np.load(sample['image_path'])
        
        # Load mask if exists
        if sample['has_mask'] and sample.get('mask_path'):
            mask = np.load(sample['mask_path'])
        else:
            # Create dummy mask
            mask = np.zeros(image.shape, dtype=np.uint8)
        
        # Ensure correct shape (H, W)
        if image.ndim == 3:
            image = image[:, :, 0]  # Take first channel
        
        # Convert to 3-channel for augmentation (albumentations requirement)
        image_3ch = np.stack([image] * 3, axis=-1)
        
        # Apply augmentation
        if self.augmentation is not None:
            augmented = self.augmentation(image=image_3ch, mask=mask)
            image_3ch = augmented['image']
            mask = augmented['mask']
        
        # Apply preprocessing
        if self.preprocessing is not None:
            preprocessed = self.preprocessing(image=image_3ch, mask=mask)
            image_3ch = preprocessed['image']
            mask = preprocessed['mask']
        
        # Convert back to single channel
        image = image_3ch[:, :, 0]
        
        # Convert to tensors
        image = torch.from_numpy(image).float().unsqueeze(0)  # (1, H, W)
        mask = torch.from_numpy(mask).long()  # (H, W)
        label = torch.tensor(sample['class_label']).long()
        has_mask = torch.tensor(sample['has_mask']).bool()
        
        return {
            'image': image,
            'mask': mask,
            'label': label,
            'has_mask': has_mask,
            'dataset': sample.get('dataset', 'unknown')
        }


def get_training_augmentation(image_size: int = 512) -> A.Compose:
    """
    Get augmentation pipeline for training
    
    Args:
        image_size: Target image size
    
    Returns:
        Albumentations Compose
    """
    return A.Compose([
        # Geometric transformations
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomRotate90(p=0.5),
        
        A.ShiftScaleRotate(
            shift_limit=0.0625,
            scale_limit=0.1,
            rotate_limit=15,
            border_mode=0,
            value=0,
            mask_value=0,
            p=0.5
        ),
        
        # Intensity transformations
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.3),
        
        # Elastic transformation
        A.ElasticTransform(
            alpha=1,
            sigma=50,
            alpha_affine=50,
            border_mode=0,
            value=0,
            mask_value=0,
            p=0.3
        ),
        
        # Grid distortion (medical imaging specific)
        A.GridDistortion(
            num_steps=5,
            distort_limit=0.3,
            border_mode=0,
            value=0,
            mask_value=0,
            p=0.3
        ),
        
        # CLAHE (already applied in preprocessing, but can add more)
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
    ])


def get_validation_augmentation() -> A.Compose:
    """
    Get augmentation pipeline for validation (no augmentation)
    
    Returns:
        Albumentations Compose (empty)
    """
    return A.Compose([])


def get_preprocessing() -> A.Compose:
    """
    Get preprocessing pipeline
    
    Returns:
        Albumentations Compose
    """
    return A.Compose([
        # Normalize to [0, 1] if not already
        # (our preprocessing already does this, so this is optional)
    ])


def create_dataloaders(train_metadata: str,
                       val_metadata: str,
                       batch_size: int = 16,
                       num_workers: int = 4,
                       image_size: int = 512,
                       use_augmentation: bool = True) -> tuple:
    """
    Create train and validation dataloaders
    
    Args:
        train_metadata: Path to training metadata
        val_metadata: Path to validation metadata
        batch_size: Batch size
        num_workers: Number of workers for data loading
        image_size: Image size
        use_augmentation: Use augmentation for training
    
    Returns:
        (train_loader, val_loader)
    """
    # Augmentation pipelines
    train_aug = get_training_augmentation(image_size) if use_augmentation else None
    val_aug = get_validation_augmentation()
    
    # Preprocessing
    preprocessing = get_preprocessing()
    
    # Create datasets
    train_dataset = OCTMultiTaskDataset(
        metadata_path=train_metadata,
        augmentation=train_aug,
        preprocessing=preprocessing
    )
    
    val_dataset = OCTMultiTaskDataset(
        metadata_path=val_metadata,
        augmentation=val_aug,
        preprocessing=preprocessing
    )
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # Drop last incomplete batch
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\nDataLoaders created:")
    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_dataset)} samples, {len(val_loader)} batches")
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test dataset
    print("="*60)
    print("OCT Multi-Task Dataset Test")
    print("="*60)
    
    # This is just a test - replace with actual paths
    metadata_path = "processed_multi_dataset/train_metadata.json"
    
    if Path(metadata_path).exists():
        # Create dataset
        dataset = OCTMultiTaskDataset(
            metadata_path=metadata_path,
            augmentation=get_training_augmentation()
        )
        
        # Get one sample
        sample = dataset[0]
        
        print(f"\nSample shapes:")
        print(f"  Image: {sample['image'].shape}")
        print(f"  Mask: {sample['mask'].shape}")
        print(f"  Label: {sample['label']}")
        print(f"  Has mask: {sample['has_mask']}")
        print(f"  Dataset: {sample['dataset']}")
        
        print("\n✓ Dataset test passed!")
    else:
        print(f"\n⚠ Metadata file not found: {metadata_path}")
        print("Run data preprocessing first!")
