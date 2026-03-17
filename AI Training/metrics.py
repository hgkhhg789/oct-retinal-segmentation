import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, classification_report
from typing import Dict, List, Optional

class AverageMeter:
    """Computes and stores the average and current value"""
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

class MultiTaskMetrics:
    def __init__(self, num_classes=3, num_seg_classes=2, class_names=None):
        self.num_classes = num_classes
        self.num_seg_classes = num_seg_classes
        self.class_names = class_names or [f'Class_{i}' for i in range(num_classes)]
        self.reset()
        
    def reset(self):
        # Segmentation metrics
        self.dice_scores = AverageMeter()
        
        # Classification metrics
        self.cls_preds = []
        self.cls_targets = []
        self.cls_accuracies = AverageMeter()
        
    def compute_dice(self, pred_logits, target, smooth=1e-5):
        """
        Tính Dice Score cho Segmentation
        pred_logits: (B, C, H, W)
        target: (B, H, W)
        """
        # 1. Chuyển Logits thành Class Index hoặc Mask
        if pred_logits.shape[1] > 1:
            pred_probs = torch.softmax(pred_logits, dim=1)
            pred_mask = torch.argmax(pred_probs, dim=1) # (B, H, W)
        else:
            # Trường hợp Binary
            pred_probs = torch.sigmoid(pred_logits)
            pred_mask = (pred_probs > 0.5).long().squeeze(1)

        # 2. Tính Dice cho Class 1 (Vùng tổn thương)
        # Flatten
        pred_flat = (pred_mask == 1).float().view(-1)
        target_flat = (target == 1).float().view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        
        dice = (2. * intersection + smooth) / (union + smooth)
        return dice

    def update(self, seg_pred, seg_target, cls_pred, cls_target, has_mask=None):
        """
        Update metrics for a batch
        """
        batch_size = seg_pred.size(0)

        # --- 1. SEGMENTATION ---
        if has_mask is not None:
            mask_indices = has_mask.bool()
            # Chỉ tính nếu batch có ít nhất 1 ảnh có mask
            if mask_indices.sum() > 0:
                # [FIXED] Gọi hàm compute_dice đã được định nghĩa bên trên
                dice = self.compute_dice(seg_pred[mask_indices], seg_target[mask_indices])
                self.dice_scores.update(dice.item(), mask_indices.sum().item())

        # --- 2. CLASSIFICATION ---
        if cls_pred is not None and cls_target is not None:
            # [QUAN TRỌNG] Lọc bỏ các mẫu có nhãn -1 (RETOUCH)
            valid_cls_mask = (cls_target != -1)
            
            if valid_cls_mask.sum() > 0:
                valid_pred = cls_pred[valid_cls_mask]
                valid_target = cls_target[valid_cls_mask]
                
                # Lấy nhãn dự đoán
                pred_labels = torch.argmax(valid_pred, dim=1)
                
                # Lưu lại để tính toán cuối epoch
                self.cls_preds.extend(pred_labels.cpu().numpy())
                self.cls_targets.extend(valid_target.cpu().numpy())
                
                # Tính Accuracy batch hiện tại
                acc = (pred_labels == valid_target).float().mean()
                self.cls_accuracies.update(acc.item(), valid_cls_mask.sum().item())

    def compute(self):
        """
        Compute final metrics for the epoch
        """
        # Classification final metrics
        if len(self.cls_targets) > 0:
            y_true = np.array(self.cls_targets)
            y_pred = np.array(self.cls_preds)
            
            # Confusion Matrix
            cm = confusion_matrix(y_true, y_pred, labels=range(self.num_classes))
            
            # F1 Score
            f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
            
            accuracy = accuracy_score(y_true, y_pred)
        else:
            cm = np.zeros((self.num_classes, self.num_classes))
            f1 = 0.0
            accuracy = 0.0
            
        return {
            'segmentation': {
                'dice': self.dice_scores.avg,
                # IoU xấp xỉ Dice / (2 - Dice)
                'iou': self.dice_scores.avg / (2 - self.dice_scores.avg + 1e-6) 
            },
            'classification': {
                'accuracy': accuracy,
                'f1_macro': f1,
                'confusion_matrix': cm
            }
        }

    def print_results(self):
        results = self.compute()
        print("\n" + "-"*40)
        print("📊 Epoch Metrics:")
        print(f"   Segmentation Dice: {results['segmentation']['dice']:.4f}")
        print(f"   Classification Acc: {results['classification']['accuracy']:.4f}")
        print(f"   Classification F1 : {results['classification']['f1_macro']:.4f}")
        
        # In report chi tiết nếu có dữ liệu
        if len(self.cls_targets) > 0:
            print("\n   Classification Report:")
            print(classification_report(
                self.cls_targets, 
                self.cls_preds, 
                target_names=self.class_names,
                zero_division=0
            ))
        print("-"*40 + "\n")

# --- Helper Functions for Visualization ---

def plot_confusion_matrix(cm, class_names, save_path=None):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_metrics_history(history, save_path=None):
    epochs = range(len(history['train_loss']))
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Loss
    axes[0].plot(epochs, history['train_loss'], label='Train Loss')
    axes[0].plot(epochs, history['val_loss'], label='Val Loss')
    axes[0].set_title('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Dice
    axes[1].plot(epochs, history['train_dice'], label='Train Dice')
    axes[1].plot(epochs, history['val_dice'], label='Val Dice')
    axes[1].set_title('Segmentation Dice')
    axes[1].legend()
    axes[1].grid(True)
    
    # Accuracy
    axes[2].plot(epochs, history['train_acc'], label='Train Acc')
    axes[2].plot(epochs, history['val_acc'], label='Val Acc')
    axes[2].set_title('Classification Accuracy')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()