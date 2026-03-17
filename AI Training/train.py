"""
Main Training Script cho Multi-Task U-Net

Chạy training với best practices để đạt:
- Dice Score: >90%
- Classification Accuracy: ≥95%
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, ReduceLROnPlateau
import argparse
import yaml
from pathlib import Path
import random
import numpy as np

from model_architecture import create_model
from loss_functions import MultiTaskLoss
from dataset import create_dataloaders
from trainer import Trainer


def set_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_optimizer(model: nn.Module, config: dict) -> optim.Optimizer:
    """
    Create optimizer
    
    Args:
        model: Model to optimize
        config: Configuration dictionary
    
    Returns:
        Optimizer
    """
    optimizer_name = config.get('optimizer', 'adamw').lower()
    lr = config.get('learning_rate', 1e-4)
    weight_decay = config.get('weight_decay', 1e-5)
    
    if optimizer_name == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    elif optimizer_name == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay,
            nesterov=True
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    return optimizer


def get_scheduler(optimizer: optim.Optimizer, config: dict):
    """
    Create learning rate scheduler
    
    Args:
        optimizer: Optimizer
        config: Configuration dictionary
    
    Returns:
        Scheduler
    """
    scheduler_name = config.get('scheduler', 'cosine').lower()
    
    if scheduler_name == 'cosine':
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=config.get('T_0', 10),
            T_mult=config.get('T_mult', 2),
            eta_min=config.get('eta_min', 1e-6)
        )
    elif scheduler_name == 'plateau':
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            verbose=True,
            min_lr=1e-6
        )
    elif scheduler_name == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.get('step_size', 10),
            gamma=config.get('gamma', 0.1)
        )
    else:
        scheduler = None
    
    return scheduler


def main(config_path: str):
    """
    Main training function
    
    Args:
        config_path: Path to config YAML file
    """
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print("="*60)
    print("OCT Multi-Task U-Net Training")
    print("="*60)
    print(f"Config: {config_path}\n")
    
    # Set seed
    set_seed(config.get('seed', 42))
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    # ============================================================
    # DATA
    # ============================================================
    print("\n" + "="*60)
    print("Loading Data")
    print("="*60)
    
    train_loader, val_loader = create_dataloaders(
        train_metadata=config['data']['train_metadata'],
        val_metadata=config['data']['val_metadata'],
        batch_size=config['training']['batch_size'],
        num_workers=config['data']['num_workers'],
        image_size=config['data']['image_size'],
        use_augmentation=config['data']['use_augmentation']
    )
    
    # ============================================================
    # MODEL
    # ============================================================
    print("\n" + "="*60)
    print("Creating Model")
    print("="*60)
    
    model = create_model(config['model'])
    
    # Print model info
    params = model.get_num_params()
    print(f"\nModel Parameters:")
    for key, value in params.items():
        print(f"  {key}: {value:,}")
    
    # ============================================================
    # LOSS FUNCTION
    # ============================================================
    print("\n" + "="*60)
    print("Creating Loss Function")
    print("="*60)
    
    # Class weights for imbalanced data (optional)
    class_weights = None
    if 'class_weights' in config['loss']:
        class_weights = torch.tensor(config['loss']['class_weights']).float()
    
    criterion = MultiTaskLoss(
        num_classes=config['model']['num_classes'],
        num_seg_classes=config['model']['num_seg_classes'],
        seg_weight=config['loss'].get('seg_weight', 1.0),
        cls_weight=config['loss'].get('cls_weight', 1.0),
        deep_sup_weight=config['loss'].get('deep_sup_weight', 0.5),
        use_focal=config['loss'].get('use_focal', True),
        focal_gamma=config['loss'].get('focal_gamma', 2.0),
        use_tversky=config['loss'].get('use_tversky', True),
        label_smoothing=config['loss'].get('label_smoothing', 0.1),
        class_weights=class_weights,
        learned_task_weights=config['loss'].get('learned_task_weights', True)
    )
    
    print("Loss function created with:")
    print(f"  Focal Loss: {config['loss'].get('use_focal', True)}")
    print(f"  Tversky Loss: {config['loss'].get('use_tversky', True)}")
    print(f"  Learned Task Weights: {config['loss'].get('learned_task_weights', True)}")
    
    # ============================================================
    # OPTIMIZER & SCHEDULER
    # ============================================================
    print("\n" + "="*60)
    print("Creating Optimizer & Scheduler")
    print("="*60)
    
    optimizer = get_optimizer(model, config['training'])
    scheduler = get_scheduler(optimizer, config['training'])
    
    print(f"Optimizer: {config['training'].get('optimizer', 'adamw')}")
    print(f"Learning Rate: {config['training'].get('learning_rate', 1e-4)}")
    print(f"Scheduler: {config['training'].get('scheduler', 'cosine')}")
    
    # ============================================================
    # TRAINER
    # ============================================================
    print("\n" + "="*60)
    print("Creating Trainer")
    print("="*60)
    
    class_names = config['data'].get('class_names', ['NORMAL', 'AMD', 'DME'])
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        output_dir=config['training']['output_dir'],
        use_amp=config['training'].get('use_amp', True),
        gradient_accumulation_steps=config['training'].get('gradient_accumulation_steps', 1),
        max_grad_norm=config['training'].get('max_grad_norm', 1.0),
        checkpoint_frequency=config['training'].get('checkpoint_frequency', 1),
        num_classes=config['model']['num_classes'],
        class_names=class_names
    )
    
    # ============================================================
    # TRAINING
    # ============================================================
    print("\n" + "="*60)
    print("Starting Training")
    print("="*60)
    
    trainer.train(
        num_epochs=config['training']['num_epochs'],
        early_stopping_patience=config['training'].get('early_stopping_patience', 15),
        resume_from=config['training'].get('resume_from', None)
    )
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Multi-Task U-Net')
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to config file'
    )
    
    args = parser.parse_args()
    
    main(args.config)
