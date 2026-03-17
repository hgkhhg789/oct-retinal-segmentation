"""
Training Pipeline cho Multi-Task U-Net

Features:
- Mixed precision training (AMP)
- Gradient accumulation
- Learning rate scheduling
- Early stopping
- Model checkpointing
- TensorBoard logging
- Automatic mixed precision
- Gradient clipping

Target: Dice >90%, Accuracy ≥95%
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
# [FIXED] Import từ module mới chuẩn của PyTorch
from torch.amp import GradScaler, autocast 
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
from typing import Dict, Optional, Tuple
import time
from datetime import datetime

from model_architecture import MultiTaskUNet
from loss_functions import MultiTaskLoss
from metrics import MultiTaskMetrics, plot_confusion_matrix, plot_metrics_history


class EarlyStopping:
    """
    Early stopping để tránh overfitting
    """
    
    def __init__(self,
                 patience: int = 10,
                 min_delta: float = 1e-4,
                 mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'min':
            self.is_better = lambda a, b: a < b - min_delta
        else:
            self.is_better = lambda a, b: a > b + min_delta
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


class AverageMeter:
    """
    Computes and stores the average and current value
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class Trainer:
    """
    Main training class
    """
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 criterion: nn.Module,
                 optimizer: torch.optim.Optimizer,
                 scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                 device: str = 'cuda',
                 output_dir: str = './checkpoints',
                 use_amp: bool = True,
                 gradient_accumulation_steps: int = 1,
                 max_grad_norm: float = 1.0,
                 checkpoint_frequency: int = 1,
                 num_classes: int = 3,
                 class_names: Optional[list] = None):
        
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_amp = use_amp
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.checkpoint_frequency = checkpoint_frequency
        
        # [FIXED]: Đẩy Loss Function lên device (quan trọng vì Loss này có learnable parameters)
        if hasattr(self.criterion, 'to'):
            self.criterion.to(self.device)
        
        # Metrics
        self.class_names = class_names or [f'Class_{i}' for i in range(num_classes)]
        self.train_metrics = MultiTaskMetrics(
            num_classes=num_classes,
            num_seg_classes=2,
            class_names=self.class_names
        )
        self.val_metrics = MultiTaskMetrics(
            num_classes=num_classes,
            num_seg_classes=2,
            class_names=self.class_names
        )
        
        # Mixed precision scaler
        # [FIXED]: Cập nhật Scaler với tham số enabled
        self.scaler = GradScaler(enabled=use_amp)
        
        # History
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_dice': [],
            'val_dice': [],
            'train_acc': [],
            'val_acc': [],
            'lr': []
        }
        
        # Best metrics
        self.best_dice = 0.0
        self.best_acc = 0.0
        self.best_epoch = 0
        
        print(f"Trainer initialized on device: {device}")
        print(f"AMP enabled: {use_amp}")
        print(f"Gradient accumulation steps: {gradient_accumulation_steps}")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        self.train_metrics.reset()
        
        # Loss meters
        total_loss_meter = AverageMeter()
        seg_loss_meter = AverageMeter()
        cls_loss_meter = AverageMeter()
        
        # Progress bar
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            labels = batch['label'].to(self.device)
            has_mask = batch.get('has_mask', torch.ones(images.size(0), dtype=torch.bool)).to(self.device)
            
            # --- [DEBUG START] Kiểm tra Mask ---
            # Chỉ in thông tin cho 10 batch đầu tiên của mỗi epoch để tránh spam
            if batch_idx < 10: 
                num_masks = has_mask.sum().item()
                if num_masks > 0:
                    # Lấy giá trị unique của mask đầu tiên có mask
                    first_valid_mask = masks[has_mask][0]
                    unique_vals = torch.unique(first_valid_mask).cpu().numpy()
                    tqdm.write(f"[DEBUG B{batch_idx}] Có {num_masks} ảnh mask. Unique vals: {unique_vals}")
                else:
                    tqdm.write(f"[DEBUG B{batch_idx}] Toàn bộ batch là Classification (Không mask)")
            # --- [DEBUG END] ---

            # Forward pass with AMP
            # [FIXED]: Cú pháp autocast mới (device_type='cuda')
            with autocast(device_type='cuda', enabled=self.use_amp):
                outputs = self.model(images)
                loss_dict = self.criterion(outputs, masks, labels, has_mask)
                loss = loss_dict['total_loss']
                
                # Scale loss for gradient accumulation
                loss = loss / self.gradient_accumulation_steps
            
            # Backward pass
            self.scaler.scale(loss).backward()
            
            # Update weights
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
                
                self.optimizer.zero_grad()
            
            # Update metrics
            with torch.no_grad():
                self.train_metrics.update(
                    seg_pred=outputs['seg_output'],
                    seg_target=masks,
                    cls_pred=outputs['cls_output'],
                    cls_target=labels,
                    has_mask=has_mask
                )
            
            # Update loss meters
            batch_size = images.size(0)
            total_loss_meter.update(loss_dict['total_loss'].item(), batch_size)
            seg_loss_meter.update(loss_dict['seg_loss'].item(), batch_size)
            cls_loss_meter.update(loss_dict['cls_loss'].item(), batch_size)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{total_loss_meter.avg:.4f}",
                'seg': f"{seg_loss_meter.avg:.4f}",
                'cls': f"{cls_loss_meter.avg:.4f}"
            })
        
        # Compute epoch metrics
        results = self.train_metrics.compute()
        
        return {
            'loss': total_loss_meter.avg,
            'seg_loss': seg_loss_meter.avg,
            'cls_loss': cls_loss_meter.avg,
            'dice': results['segmentation']['dice'],
            'accuracy': results['classification']['accuracy']
        }
    
    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        self.val_metrics.reset()
        
        # Loss meters
        total_loss_meter = AverageMeter()
        seg_loss_meter = AverageMeter()
        cls_loss_meter = AverageMeter()
        
        # Progress bar
        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch} [Val]')
        
        for batch in pbar:
            # Move to device
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            labels = batch['label'].to(self.device)
            has_mask = batch.get('has_mask', torch.ones(images.size(0), dtype=torch.bool)).to(self.device)
            
            # Forward pass
            # [FIXED]: Thêm autocast cho validation
            with autocast(device_type='cuda', enabled=self.use_amp):
                outputs = self.model(images)
                loss_dict = self.criterion(outputs, masks, labels, has_mask)
            
            # Update metrics
            self.val_metrics.update(
                seg_pred=outputs['seg_output'],
                seg_target=masks,
                cls_pred=outputs['cls_output'],
                cls_target=labels,
                has_mask=has_mask
            )
            
            # Update loss meters
            batch_size = images.size(0)
            total_loss_meter.update(loss_dict['total_loss'].item(), batch_size)
            seg_loss_meter.update(loss_dict['seg_loss'].item(), batch_size)
            cls_loss_meter.update(loss_dict['cls_loss'].item(), batch_size)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{total_loss_meter.avg:.4f}",
                'seg': f"{seg_loss_meter.avg:.4f}",
                'cls': f"{cls_loss_meter.avg:.4f}"
            })
        
        # Compute epoch metrics
        results = self.val_metrics.compute()
        
        return {
            'loss': total_loss_meter.avg,
            'seg_loss': seg_loss_meter.avg,
            'cls_loss': cls_loss_meter.avg,
            'dice': results['segmentation']['dice'],
            'accuracy': results['classification']['accuracy'],
            'results': results
        }
    
    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'history': self.history,
            'best_dice': self.best_dice,
            'best_acc': self.best_acc
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save latest
        checkpoint_path = self.output_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best
        if is_best:
            best_path = self.output_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"✓ Best model saved! Dice: {metrics['dice']:.4f}, Acc: {metrics['accuracy']:.4f}")
    
    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.history = checkpoint.get('history', self.history)
        self.best_dice = checkpoint.get('best_dice', 0.0)
        self.best_acc = checkpoint.get('best_acc', 0.0)
        
        print(f"✓ Loaded checkpoint from epoch {checkpoint['epoch']}")
        
        return checkpoint['epoch']
    
    def train(self,
              num_epochs: int,
              early_stopping_patience: int = 15,
              resume_from: Optional[str] = None):
        start_epoch = 0
        
        if resume_from is not None:
            start_epoch = self.load_checkpoint(resume_from) + 1
        
        early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            mode='max'
        )
        
        print("\n" + "="*60)
        print("Starting Training")
        print("="*60)
        print(f"Epochs: {num_epochs}")
        print(f"Device: {self.device}")
        print(f"Train samples: {len(self.train_loader.dataset)}")
        print(f"Val samples: {len(self.val_loader.dataset)}")
        print("="*60 + "\n")
        
        start_time = time.time()
        
        for epoch in range(start_epoch, num_epochs):
            epoch_start = time.time()
            
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate(epoch)
            
            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['dice'])
                else:
                    self.scheduler.step()
            
            # Get current LR
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_dice'].append(train_metrics['dice'])
            self.history['val_dice'].append(val_metrics['dice'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['lr'].append(current_lr)
            
            # Check if best model
            is_best = val_metrics['dice'] > self.best_dice
            if is_best:
                self.best_dice = val_metrics['dice']
                self.best_acc = val_metrics['accuracy']
                self.best_epoch = epoch
            
            # Print epoch summary
            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch} Summary (Time: {epoch_time:.2f}s):")
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
                  f"Dice: {train_metrics['dice']:.4f}, "
                  f"Acc: {train_metrics['accuracy']:.4f}")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
                  f"Dice: {val_metrics['dice']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.4f}")
            print(f"  LR: {current_lr:.2e}")
            print(f"  Best - Dice: {self.best_dice:.4f} (Epoch {self.best_epoch}), "
                  f"Acc: {self.best_acc:.4f}")
            
            # Save checkpoint
            if (epoch + 1) % self.checkpoint_frequency == 0:
                self.save_checkpoint(epoch, val_metrics, is_best)
            
            # Early stopping
            if early_stopping(val_metrics['dice']):
                print(f"\n✓ Early stopping triggered at epoch {epoch}")
                break
        
        # Training completed
        total_time = time.time() - start_time
        print("\n" + "="*60)
        print("Training Completed!")
        print("="*60)
        print(f"Total time: {total_time/3600:.2f} hours")
        print(f"Best Dice: {self.best_dice:.4f} at epoch {self.best_epoch}")
        print(f"Best Accuracy: {self.best_acc:.4f}")
        print("="*60)
        
        # Save final checkpoint
        self.save_checkpoint(epoch, val_metrics, is_best=False)
        
        # Save history
        history_path = self.output_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print(f"\n✓ Training history saved to {history_path}")
        
        # Plot metrics
        try:
            plot_metrics_history(
                self.history,
                save_path=str(self.output_dir / 'training_curves.png')
            )
        except Exception as e:
            print(f"Error plotting metrics: {e}")
        
        # Final validation with detailed metrics
        print("\n" + "="*60)
        print("Final Validation Metrics")
        print("="*60)
        self.val_metrics.print_results()
        
        # Plot confusion matrix
        try:
            results = self.val_metrics.compute()
            cm = results['classification']['confusion_matrix']
            plot_confusion_matrix(
                cm,
                self.class_names,
                save_path=str(self.output_dir / 'confusion_matrix.png')
            )
        except Exception as e:
            print(f"Error plotting confusion matrix: {e}")


if __name__ == "__main__":
    print("Training Pipeline Ready!")
    print("Use this module with your dataset and config")