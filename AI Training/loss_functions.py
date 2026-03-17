"""
Composite Loss Function cho Multi-Task U-Net

Kết hợp:
1. Segmentation Loss (Dice + Focal Loss)
2. Classification Loss (CrossEntropy + Label Smoothing)
3. Deep Supervision Loss
4. Task balancing với learned weights

Target: Optimize cả segmentation (Dice >90%) và classification (Acc ≥95%)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional


class DiceLoss(nn.Module):
    """
    Dice Loss cho segmentation
    Đặc biệt hiệu quả với imbalanced data (lesion vs background)
    """
    
    def __init__(self, smooth: float = 1.0, reduction: str = 'mean'):
        """
        Args:
            smooth: Smoothing constant để tránh division by zero
            reduction: 'mean' hoặc 'sum'
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions (B, C, H, W) - logits hoặc probabilities
            target: Ground truth (B, H, W) - class indices
            
        Returns:
            Dice loss value
        """
        # Convert logits to probabilities
        if pred.dim() == 4:
            pred = F.softmax(pred, dim=1)
        
        # One-hot encode target
        num_classes = pred.shape[1]
        target_one_hot = F.one_hot(target.long(), num_classes=num_classes)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()
        
        # Flatten
        pred = pred.contiguous().view(-1)
        target_one_hot = target_one_hot.contiguous().view(-1)
        
        # Dice coefficient
        intersection = (pred * target_one_hot).sum()
        union = pred.sum() + target_one_hot.sum()
        
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        
        # Dice loss
        loss = 1.0 - dice
        
        return loss


class FocalLoss(nn.Module):
    """
    Focal Loss để focus vào hard examples
    Đặc biệt tốt cho classification với class imbalance
    """
    
    def __init__(self,
                 alpha: Optional[torch.Tensor] = None,
                 gamma: float = 2.0,
                 reduction: str = 'mean'):
        """
        Args:
            alpha: Class weights (C,)
            gamma: Focusing parameter
            reduction: 'mean', 'sum', or 'none'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions (B, C) for classification or (B, C, H, W) for segmentation
            target: Ground truth (B,) for classification or (B, H, W) for segmentation
        """
        # Compute cross entropy
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        
        # Compute p_t
        p_t = torch.exp(-ce_loss)
        
        # Compute focal loss
        focal_loss = (1 - p_t) ** self.gamma * ce_loss
        
        # Apply alpha weighting if provided
        if self.alpha is not None:
            if pred.dim() == 2:  # Classification
                alpha_t = self.alpha[target]
            else:  # Segmentation
                alpha_t = self.alpha[target]
            focal_loss = alpha_t * focal_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class TverskyLoss(nn.Module):
    """
    Tversky Loss - generalization của Dice Loss
    Cho phép điều chỉnh trade-off giữa false positives và false negatives
    """
    
    def __init__(self, alpha: float = 0.5, beta: float = 0.5, smooth: float = 1.0):
        """
        Args:
            alpha: Weight for false positives
            beta: Weight for false negatives
            smooth: Smoothing constant
        """
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions (B, C, H, W)
            target: Ground truth (B, H, W)
        """
        # Convert to probabilities
        pred = F.softmax(pred, dim=1)
        
        # One-hot encode
        num_classes = pred.shape[1]
        target_one_hot = F.one_hot(target.long(), num_classes=num_classes)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()
        
        # Flatten
        pred = pred.contiguous().view(-1)
        target_one_hot = target_one_hot.contiguous().view(-1)
        
        # True positives, false positives, false negatives
        TP = (pred * target_one_hot).sum()
        FP = ((1 - target_one_hot) * pred).sum()
        FN = (target_one_hot * (1 - pred)).sum()
        
        # Tversky index
        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        
        return 1.0 - tversky


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross Entropy với Label Smoothing
    Giảm overconfidence và cải thiện generalization
    """
    
    def __init__(self, smoothing: float = 0.1):
        """
        Args:
            smoothing: Label smoothing factor (0.0 to 1.0)
        """
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions (B, C)
            target: Ground truth (B,)
        """
        num_classes = pred.size(-1)
        log_pred = F.log_softmax(pred, dim=-1)
        
        # Compute smoothed targets
        with torch.no_grad():
            true_dist = torch.zeros_like(log_pred)
            true_dist.fill_(self.smoothing / (num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        
        loss = torch.sum(-true_dist * log_pred, dim=-1)
        
        return loss.mean()


class MultiTaskLoss(nn.Module):
    """
    Composite Loss Function cho Multi-Task Learning
    
    Tổng hợp:
    1. Segmentation Loss = Dice + Focal + Tversky
    2. Classification Loss = CrossEntropy + Focal (với label smoothing)
    3. Deep Supervision Loss
    4. Automatic task balancing
    """
    
    def __init__(self,
                 num_classes: int = 3,
                 num_seg_classes: int = 2,
                 seg_weight: float = 1.0,
                 cls_weight: float = 1.0,
                 deep_sup_weight: float = 0.5,
                 use_focal: bool = True,
                 focal_gamma: float = 2.0,
                 use_tversky: bool = True,
                 tversky_alpha: float = 0.5,
                 tversky_beta: float = 0.5,
                 label_smoothing: float = 0.1,
                 class_weights: Optional[torch.Tensor] = None,
                 learned_task_weights: bool = True):
        
        super(MultiTaskLoss, self).__init__()
        
        self.num_classes = num_classes
        self.num_seg_classes = num_seg_classes
        self.use_focal = use_focal
        self.use_tversky = use_tversky
        self.deep_sup_weight = deep_sup_weight
        
        # ============================================================
        # SEGMENTATION LOSSES
        # ============================================================
        
        # Dice Loss (primary)
        self.dice_loss = DiceLoss(smooth=1.0)
        
        # Focal Loss for segmentation
        if use_focal:
            self.seg_focal_loss = FocalLoss(gamma=focal_gamma)
        
        # Tversky Loss
        if use_tversky:
            self.tversky_loss = TverskyLoss(
                alpha=tversky_alpha,
                beta=tversky_beta
            )
        
        # ============================================================
        # CLASSIFICATION LOSSES
        # ============================================================
        
        # Cross Entropy with label smoothing
        self.cls_ce_loss = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
        
        # Focal Loss for classification
        if use_focal:
            self.cls_focal_loss = FocalLoss(
                alpha=class_weights,
                gamma=focal_gamma
            )
        
        # ============================================================
        # TASK BALANCING
        # ============================================================
        
        if learned_task_weights:
            # Learnable task weights (uncertainty-based)
            # log(σ²) formulation from "Multi-Task Learning Using Uncertainty"
            self.log_var_seg = nn.Parameter(torch.zeros(1))
            self.log_var_cls = nn.Parameter(torch.zeros(1))
        else:
            # Fixed weights
            self.register_buffer('seg_weight', torch.tensor(seg_weight))
            self.register_buffer('cls_weight', torch.tensor(cls_weight))
        
        self.learned_task_weights = learned_task_weights
    
    def compute_segmentation_loss(self,
                                  pred: torch.Tensor,
                                  target: torch.Tensor) -> torch.Tensor:
        """Compute combined segmentation loss"""
        # Dice loss (always)
        dice = self.dice_loss(pred, target)
        
        # Focal loss (optional)
        focal = 0.0
        if self.use_focal:
            focal = self.seg_focal_loss(pred, target)
        
        # Tversky loss (optional)
        tversky = 0.0
        if self.use_tversky:
            tversky = self.tversky_loss(pred, target)
        
        # Combine
        total_seg_loss = dice + 0.5 * focal + 0.5 * tversky
        
        return total_seg_loss
    
    def compute_classification_loss(self,
                                    pred: torch.Tensor,
                                    target: torch.Tensor) -> torch.Tensor:
        """Compute combined classification loss"""
        # Cross entropy with label smoothing
        ce = self.cls_ce_loss(pred, target)
        
        # Focal loss (optional)
        focal = 0.0
        if self.use_focal:
            focal = self.cls_focal_loss(pred, target)
        
        # Combine
        total_cls_loss = 0.7 * ce + 0.3 * focal
        
        return total_cls_loss
    
    def forward(self,
                outputs: Dict[str, torch.Tensor],
                seg_targets: torch.Tensor,
                cls_targets: torch.Tensor,
                has_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Compute total loss"""
        device = outputs['seg_output'].device
        
        # ============================================================
        # SEGMENTATION LOSS
        # ============================================================
        
        # Only compute for samples with masks
        if has_mask is not None:
            mask_indices = has_mask.bool()
            if mask_indices.sum() > 0:
                seg_loss = self.compute_segmentation_loss(
                    outputs['seg_output'][mask_indices],
                    seg_targets[mask_indices]
                )
            else:
                seg_loss = torch.tensor(0.0, device=device)
        else:
            seg_loss = self.compute_segmentation_loss(
                outputs['seg_output'],
                seg_targets
            )
        
        # Deep supervision loss
        deep_sup_loss = torch.tensor(0.0, device=device)
        if 'deep_sup_outputs' in outputs:
            for deep_sup_output in outputs['deep_sup_outputs']:
                if has_mask is not None and mask_indices.sum() > 0:
                    deep_sup_loss += self.compute_segmentation_loss(
                        deep_sup_output[mask_indices],
                        seg_targets[mask_indices]
                    )
                else:
                    deep_sup_loss += self.compute_segmentation_loss(
                        deep_sup_output,
                        seg_targets
                    )
            
            # Average over deep supervision levels
            deep_sup_loss = deep_sup_loss / len(outputs['deep_sup_outputs'])
        
        # Total segmentation loss
        total_seg_loss = seg_loss + self.deep_sup_weight * deep_sup_loss
        
        # ============================================================
        # CLASSIFICATION LOSS
        # ============================================================
        
        valid_cls_mask = (cls_targets != -1)
    
        if valid_cls_mask.sum() > 0:
            # Chỉ tính loss cho những ảnh có nhãn bệnh rõ ràng (Srinivasan, OCTDL)
            cls_loss = self.compute_classification_loss(
                outputs['cls_output'][valid_cls_mask],
                cls_targets[valid_cls_mask]
        )
        else:
        # Nếu cả batch toàn là ảnh RETOUCH (không có nhãn bệnh) thì loss = 0
            cls_loss = torch.tensor(0.0, device=device)
        
        # ============================================================
        # TASK BALANCING
        # ============================================================
        
        if self.learned_task_weights:
            # [FIXED] Ensure learnable parameters are on the correct device
            if self.log_var_seg.device != device:
                self.log_var_seg.data = self.log_var_seg.data.to(device)
            if self.log_var_cls.device != device:
                self.log_var_cls.data = self.log_var_cls.data.to(device)

            # Uncertainty-based weighting
            # Loss = 1/(2*σ²) * task_loss + log(σ)
            seg_precision = torch.exp(-self.log_var_seg)
            cls_precision = torch.exp(-self.log_var_cls)
            
            weighted_seg_loss = seg_precision * total_seg_loss + self.log_var_seg
            weighted_cls_loss = cls_precision * cls_loss + self.log_var_cls
        else:
            # Fixed weighting
            weighted_seg_loss = self.seg_weight * total_seg_loss
            weighted_cls_loss = self.cls_weight * cls_loss
        
        # Total loss
        total_loss = weighted_seg_loss + weighted_cls_loss
        
        # ============================================================
        # RETURN LOSS COMPONENTS
        # ============================================================
        
        loss_dict = {
            'total_loss': total_loss,
            'seg_loss': seg_loss,
            'cls_loss': cls_loss,
            'deep_sup_loss': deep_sup_loss,
            'weighted_seg_loss': weighted_seg_loss,
            'weighted_cls_loss': weighted_cls_loss
        }
        
        if self.learned_task_weights:
            loss_dict['seg_uncertainty'] = torch.exp(self.log_var_seg)
            loss_dict['cls_uncertainty'] = torch.exp(self.log_var_cls)
        
        return loss_dict


if __name__ == "__main__":
    print("="*60)
    print("Multi-Task Loss Function Test")
    print("="*60)
    
    # Create loss function
    loss_fn = MultiTaskLoss(
        num_classes=3,
        num_seg_classes=2,
        use_focal=True,
        use_tversky=True,
        learned_task_weights=True
    )
    
    # Dummy data
    batch_size = 4
    H, W = 512, 512
    
    # Model outputs
    outputs = {
        'seg_output': torch.randn(batch_size, 2, H, W),
        'cls_output': torch.randn(batch_size, 3),
        'deep_sup_outputs': [
            torch.randn(batch_size, 2, H, W),
            torch.randn(batch_size, 2, H, W)
        ]
    }
    
    # Targets
    seg_targets = torch.randint(0, 2, (batch_size, H, W))
    cls_targets = torch.randint(0, 3, (batch_size,))
    has_mask = torch.tensor([True, True, False, True])
    
    # Compute loss
    losses = loss_fn(outputs, seg_targets, cls_targets, has_mask)
    
    print("\nLoss Components:")
    for key, value in losses.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.item():.4f}")
    
    print("\n✓ Loss function test passed!")