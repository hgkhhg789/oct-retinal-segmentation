# Multi-Task U-Net Training Pipeline

Complete AI training pipeline for OCT Retinal Lesion Segmentation and Classification

**Target Performance:**
- 🎯 **Segmentation Dice Score**: >90%
- 🎯 **Classification Accuracy**: ≥95%

---

## 📦 Module Overview

### Core AI Components

1. **model_architecture.py** - Multi-Task U-Net
   - Shared encoder (ResNet34/EfficientNet-B3)
   - Dual decoder heads (Segmentation + Classification)
   - Attention mechanisms (Attention Gates + SCSE)
   - Deep supervision for better gradient flow

2. **loss_functions.py** - Composite Loss
   - Segmentation: Dice + Focal + Tversky
   - Classification: Cross Entropy + Focal (label smoothing)
   - Automatic task balancing với learned weights
   - Deep supervision loss

3. **metrics.py** - Comprehensive Metrics
   - Segmentation: Dice, IoU, Precision, Recall, F1
   - Classification: Accuracy, Precision, Recall, F1, AUC
   - Per-class metrics
   - Confusion matrix visualization

4. **dataset.py** - PyTorch Dataset
   - Multi-task data loading
   - Advanced augmentation (geometric + intensity)
   - Efficient batching

5. **trainer.py** - Training Pipeline
   - Mixed precision training (AMP)
   - Gradient accumulation
   - Learning rate scheduling
   - Early stopping
   - Auto checkpointing

6. **train.py** - Main Script
   - Config-based training
   - Easy hyperparameter tuning
   - Reproducible results

7. **inference.py** - Inference & Evaluation
   - Single image prediction
   - Batch evaluation
   - Test-Time Augmentation (TTA)
   - Visualization

8. **config.yaml** - Configuration
   - Optimized hyperparameters
   - Best practices included

---

## 🚀 Quick Start

### 1. Installation

```bash
# Already installed from data preprocessing
# Additional dependencies for training
pip install segmentation-models-pytorch
pip install pyyaml
```

### 2. Prepare Data

Make sure you've run the data preprocessing pipeline:

```bash
python process_all_datasets.py --mode full
```

This should create:
```
processed_multi_dataset/
├── train_metadata.json
├── val_metadata.json
└── test_metadata.json
```

### 3. Train Model

```bash
# Basic training
python train.py --config config.yaml

# Resume from checkpoint
python train.py --config config.yaml
```

### 4. Inference

```bash
# Single image
python inference.py \
    --model checkpoints/best_model.pth \
    --config config.yaml \
    --image path/to/image.jpg \
    --output_dir results/

# Test dataset
python inference.py \
    --model checkpoints/best_model.pth \
    --config config.yaml \
    --test_metadata processed_multi_dataset/test_metadata.json \
    --use_tta \
    --output_dir results/
```

---

## 📊 Model Architecture

```
Input Image (1, 512, 512)
         ↓
    [ENCODER - ResNet34/EfficientNet-B3]
         ↓
    Bottleneck Features
         ↓
    ┌────────┴────────┐
    ↓                 ↓
[SEGMENTATION]  [CLASSIFICATION]
    DECODER         HEAD
    ↓                 ↓
Attention Gates   Global Pool
SCSE Blocks       FC Layers
    ↓                 ↓
Seg Output        Cls Output
(2, 512, 512)     (3,)
```

### Key Features:

1. **Shared Encoder**
   - Transfer learning from ImageNet
   - Options: ResNet34, EfficientNet-B3, ResNet50
   - Feature extraction for both tasks

2. **Segmentation Decoder**
   - U-Net style skip connections
   - Attention gates (focus on lesions)
   - SCSE blocks (channel + spatial attention)
   - Deep supervision (auxiliary losses)

3. **Classification Head**
   - Global average pooling
   - FC layers with dropout
   - Regularization for generalization

### Parameters:
- **ResNet34**: ~25M parameters
- **EfficientNet-B3**: ~14M parameters

---

## 🎯 Training Strategy

### Recommended: Two-Stage Training

**Stage 1: Warm-up (Epochs 1-20)**
```python
# Freeze encoder
model.freeze_encoder()

# Higher learning rate
learning_rate = 1e-3

# Train decoder and heads only
```

**Stage 2: Fine-tuning (Epochs 21-100)**
```python
# Unfreeze encoder
model.unfreeze_encoder()

# Lower learning rate
learning_rate = 1e-4

# Train entire network
```

### Loss Function Strategy

```python
# Composite Loss = Segmentation + Classification

Segmentation Loss:
  = Dice Loss          (primary, handles imbalance)
  + 0.5 × Focal Loss   (focus on hard examples)
  + 0.5 × Tversky Loss (FP/FN control)
  + Deep Supervision   (auxiliary losses)

Classification Loss:
  = 0.7 × CrossEntropy (with label smoothing)
  + 0.3 × Focal Loss   (class imbalance)

Total Loss:
  = w_seg × Seg_Loss + w_cls × Cls_Loss
  (weights learned automatically)
```

---

## 🔧 Hyperparameter Tuning

### Critical Parameters

**For High Dice Score (>90%):**
```yaml
model:
  use_attention: true
  use_scse: true
  use_deep_supervision: true

loss:
  use_tversky: true
  tversky_alpha: 0.5  # Adjust for FP/FN trade-off
  tversky_beta: 0.5
```

**For High Accuracy (≥95%):**
```yaml
loss:
  label_smoothing: 0.1  # Prevent overconfidence
  use_focal: true
  focal_gamma: 2.0

training:
  batch_size: 16
  learning_rate: 1.0e-4
```

### Learning Rate Scheduling

**Option 1: Cosine Annealing (Recommended)**
```yaml
scheduler: 'cosine'
T_0: 10
T_mult: 2
eta_min: 1.0e-6
```

**Option 2: ReduceLROnPlateau**
```yaml
scheduler: 'plateau'
# Reduces LR when validation metric plateaus
```

---

## 📈 Expected Training Curves

### Ideal Progression:

```
Epoch  | Train Dice | Val Dice | Train Acc | Val Acc | LR
-------|-----------|----------|-----------|---------|--------
1-5    | 0.65-0.75 | 0.60-0.70| 0.75-0.85 | 0.70-0.80| 1e-4
6-15   | 0.80-0.85 | 0.75-0.82| 0.88-0.92 | 0.85-0.90| 1e-4
16-30  | 0.88-0.91 | 0.85-0.89| 0.93-0.96 | 0.92-0.95| 5e-5
31-50  | 0.91-0.93 | 0.90-0.92| 0.96-0.97 | 0.95-0.97| 1e-5
```

### Warning Signs:

❌ **Overfitting:**
- Val Dice decreases while Train Dice increases
- Solution: Increase dropout, more augmentation, early stopping

❌ **Underfitting:**
- Both Train and Val Dice plateau low
- Solution: Increase model capacity, reduce regularization

❌ **Task Imbalance:**
- One task dominates (e.g., 99% accuracy but 60% Dice)
- Solution: Adjust task weights or use learned weights

---

## 💾 Checkpointing & Resume

### Auto-saved Files:

```
checkpoints/
├── best_model.pth              # Best validation Dice
├── checkpoint_epoch_10.pth     # Periodic checkpoints
├── checkpoint_epoch_20.pth
├── training_history.json       # Metrics history
├── training_curves.png         # Loss/metrics plots
└── confusion_matrix.png        # Classification CM
```

### Resume Training:

```yaml
# In config.yaml
training:
  resume_from: './checkpoints/checkpoint_epoch_50.pth'
```

---

## 🧪 Advanced Techniques

### 1. Test-Time Augmentation (TTA)

```python
# Inference with TTA
python inference.py \
    --model best_model.pth \
    --config config.yaml \
    --test_metadata test.json \
    --use_tta  # +1-2% Dice improvement
```

### 2. Progressive Resizing

Train với increasing image sizes:
- Epochs 1-20: 256×256
- Epochs 21-50: 384×384
- Epochs 51+: 512×512

### 3. Mixup / CutMix

Add to dataset.py for better generalization:
```python
# Mixup: blend two images
# CutMix: paste patch from one image to another
```

### 4. Ensemble

Combine multiple models:
```python
models = [model1, model2, model3]
predictions = [m(image) for m in models]
final = average(predictions)
```

---

## 🎓 Troubleshooting

### Issue 1: OOM (Out of Memory)

**Solutions:**
```yaml
training:
  batch_size: 8  # Reduce batch size
  gradient_accumulation_steps: 2  # Maintain effective batch size
```

Or reduce image size:
```yaml
data:
  image_size: 384  # Instead of 512
```

### Issue 2: Slow Training

**Solutions:**
- Use mixed precision: `use_amp: true`
- More workers: `num_workers: 8`
- Pin memory: enabled by default
- Use SSD for data storage

### Issue 3: Poor Segmentation

**Check:**
- Class balance (background vs lesion)
- Augmentation strength
- Loss weights
- Deep supervision enabled

**Try:**
```yaml
loss:
  tversky_alpha: 0.3  # Focus more on recall
  tversky_beta: 0.7
```

### Issue 4: Poor Classification

**Check:**
- Class distribution (NORMAL/AMD/DME balance)
- Label smoothing
- Focal loss gamma

**Try:**
```yaml
loss:
  label_smoothing: 0.15
  focal_gamma: 3.0
  class_weights: [1.0, 1.5, 1.5]  # If NORMAL >> AMD, DME
```

---

## 📊 Evaluation Metrics

### Segmentation Metrics:

```python
Dice Score = 2 × |Pred ∩ GT| / (|Pred| + |GT|)
IoU = |Pred ∩ GT| / |Pred ∪ GT|
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
```

**Target:** Dice >90%

### Classification Metrics:

```python
Accuracy = Correct / Total
Precision (per-class)
Recall (per-class)
F1-Score (per-class)
AUC-ROC
```

**Target:** Accuracy ≥95%

---

## 🔬 Experiment Tracking

### Option 1: TensorBoard

```python
# Add to trainer.py
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/experiment_1')
writer.add_scalar('Loss/train', loss, epoch)
writer.add_scalar('Dice/val', dice, epoch)
```

View:
```bash
tensorboard --logdir runs/
```

### Option 2: Weights & Biases

```python
import wandb

wandb.init(project='oct-multitask')
wandb.config.update(config)
wandb.log({'dice': dice, 'accuracy': acc})
```

---

## 📈 Performance Benchmarks

### Single RTX 3090:

| Batch Size | Image Size | Time/Epoch | GPU Memory |
|------------|-----------|------------|------------|
| 8          | 512×512   | ~8 min     | ~8 GB      |
| 16         | 512×512   | ~12 min    | ~14 GB     |
| 32         | 512×512   | ~20 min    | ~22 GB     |
| 16         | 768×768   | ~25 min    | ~20 GB     |

### Expected Total Training Time:

- ResNet34: 10-15 hours (50 epochs)
- EfficientNet-B3: 15-20 hours (50 epochs)

---

## 🎯 Achieving Target Metrics

### Checklist for >90% Dice:

- [ ] Use attention mechanisms
- [ ] Enable deep supervision
- [ ] Proper data augmentation
- [ ] Class balancing (if imbalanced)
- [ ] Tversky loss enabled
- [ ] Sufficient training epochs (≥30)
- [ ] Learning rate scheduling
- [ ] TTA for final evaluation

### Checklist for ≥95% Accuracy:

- [ ] Label smoothing enabled
- [ ] Focal loss for class imbalance
- [ ] Strong augmentation
- [ ] Pretrained encoder
- [ ] Sufficient training data per class
- [ ] Proper validation split
- [ ] Early stopping to prevent overfitting

---

## 📚 References

### Papers:
1. U-Net (Ronneberger et al., 2015)
2. Attention U-Net (Oktay et al., 2018)
3. Multi-Task Learning Using Uncertainty (Kendall et al., 2018)
4. Focal Loss (Lin et al., 2017)

### Code References:
- segmentation-models-pytorch
- Albumentations
- PyTorch Lightning (optional)

---

## 🚀 Next Steps

After achieving target metrics:

1. **Model Optimization**
   - ONNX export
   - TensorRT optimization
   - Quantization (INT8)

2. **Deployment**
   - FastAPI backend
   - ReactJS frontend
   - Docker containerization

3. **Production**
   - A/B testing
   - Monitoring
   - Continuous learning

---

**Good luck reaching 90%+ Dice and 95%+ Accuracy! 🎯**
