# Multi-Dataset Processing Guide

Hướng dẫn chi tiết xử lý 4 bộ dữ liệu OCT cho dự án Multi-Task U-Net

## 📚 Datasets Overview

### 1. Srinivasan 2014

**Paper**: "Fully automated detection of diabetic macular edema and dry age-related macular degeneration from optical coherence tomography images"

**Thông tin**:
- **Size**: ~84,000 B-scans
- **Classes**: 3 classes
  - NORMAL (Bình thường)
  - AMD (Age-related Macular Degeneration - Thoái hóa điểm vàng)
  - DME (Diabetic Macular Edema - Phù hoàng điểm do đái tháo đường)
- **Task**: Classification only (không có mask)
- **Format**: JPEG images

**Cấu trúc thư mục mong đợi**:
```
2014_BOE_Srinivasan/
├── train/
│   ├── NORMAL/
│   │   ├── img_001.jpeg
│   │   └── ...
│   ├── AMD/
│   │   └── ...
│   └── DME/
│       └── ...
└── test/
    ├── NORMAL/
    ├── AMD/
    └── DME/
```

**Đặc điểm**:
- Dataset lớn nhất về số lượng
- Chất lượng ảnh đồng nhất
- Tốt cho training classification branch
- Không có ground truth segmentation

---

### 2. Chiu 2015

**Paper**: "Kernel regression based segmentation of optical coherence tomography images with diabetic macular edema"

**Thông tin**:
- **Size**: ~100 volumes (mỗi volume có nhiều B-scans)
- **Classes**: Chủ yếu DME với fluid
- **Task**: Fluid segmentation (phân đoạn vùng dịch)
- **Format**: Images + Binary masks
- **Mask type**: Binary (fluid vs background)

**Cấu trúc thư mục mong đợi**:
```
2015_BOE_Chiu/
├── images/
│   ├── subject_001_slice_001.png
│   ├── subject_001_slice_002.png
│   └── ...
└── masks/
    ├── subject_001_slice_001.png
    ├── subject_001_slice_002.png
    └── ...
```

**Đặc điểm**:
- Expert-annotated masks chất lượng cao
- Focus vào DME cases
- Mask chỉ đánh dấu vùng dịch (fluid regions)
- Rất quan trọng cho training segmentation branch

---

### 3. OCTDL

**Description**: OCT Disease Large-scale Dataset

**Thông tin**:
- **Size**: Có thể lên tới 100,000+ images
- **Classes**: 5 classes
  - NORMAL
  - AMD
  - DME
  - CNV (Choroidal Neovascularization)
  - DRUSEN
- **Task**: Classification + optional segmentation
- **Format**: Đa dạng

**Cấu trúc thư mục có thể**:

Option 1 - By class:
```
OCTDL/
├── images/
│   ├── NORMAL/
│   ├── AMD/
│   ├── DME/
│   ├── CNV/
│   └── DRUSEN/
└── masks/ (optional)
```

Option 2 - By split:
```
OCTDL/
├── train/
│   ├── NORMAL/
│   └── ...
├── val/
└── test/
```

Option 3 - With CSV labels:
```
OCTDL/
├── images/
│   ├── img_0001.png
│   └── ...
├── train_labels.csv
├── val_labels.csv
└── test_labels.csv
```

**Đặc điểm**:
- Dataset đa dạng nhất
- Nhiều loại bệnh
- Có thể có hoặc không có masks
- Tốt cho generalization

---

### 4. RETOUCH Challenge

**Description**: Retinal OCT Fluid Detection and Segmentation Challenge

**Thông tin**:
- **Size**: ~70 volumes với annotations
- **Vendors**: 3 OCT machines khác nhau
  - Cirrus (Zeiss)
  - Spectralis (Heidelberg)
  - Topcon
- **Classes**: DME với 3 loại fluid
  - IRF (Intraretinal Fluid - Dịch trong võng mạc)
  - SRF (Subretinal Fluid - Dịch dưới võng mạc)
  - PED (Pigment Epithelial Detachment - Bong tách biểu mô sắc tố)
- **Task**: Multi-class fluid segmentation
- **Format**: 3D volumes với 2D annotations

**Cấu trúc thư mục mong đợi**:
```
RETOUCH/
├── Cirrus/
│   ├── Images/
│   │   ├── patient_001.tif
│   │   └── ...
│   └── Annotations/
│       ├── patient_001.png
│       └── ...
├── Spectralis/
│   ├── Images/
│   └── Annotations/
└── Topcon/
    ├── Images/
    └── Annotations/
```

**Đặc điểm**:
- Multi-vendor (đa thiết bị)
- Multi-class segmentation
- Challenge dataset (chất lượng cao)
- Tốt cho testing model generalization

---

## 🔧 Installation

### 1. Clone/Setup

```bash
# Tạo thư mục project
mkdir oct_project
cd oct_project

# Copy các files từ repository
# oct_preprocessing.py
# oct_multi_dataset_loader.py
# process_all_datasets.py
# requirements.txt
```

### 2. Install Dependencies

```bash
# Tạo virtual environment (khuyến nghị)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc
venv\Scripts\activate  # Windows

# Install requirements
pip install -r requirements.txt
```

### 3. Organize Datasets

Tổ chức datasets theo cấu trúc:

```
oct_project/
├── datasets/
│   ├── 2014_BOE_Srinivasan/
│   ├── 2015_BOE_Chiu/
│   ├── OCTDL/
│   └── RETOUCH/
├── oct_preprocessing.py
├── oct_multi_dataset_loader.py
├── process_all_datasets.py
└── requirements.txt
```

---

## 🚀 Usage

### Quick Start

#### 1. Kiểm tra datasets

```python
from oct_multi_dataset_loader import MultiDatasetManager

manager = MultiDatasetManager(
    srinivasan_root='./datasets/2014_BOE_Srinivasan',
    chiu_root='./datasets/2015_BOE_Chiu',
    octdl_root='./datasets/OCTDL',
    retouch_root='./datasets/RETOUCH',
    output_dir='./processed_data'
)

# Xem thống kê
stats = manager.get_all_stats()
```

#### 2. Load và merge datasets

```python
# Load tất cả
all_samples = manager.load_all_datasets(split='all')

print(f"Total samples: {len(all_samples)}")
```

#### 3. Tạo splits

```python
from oct_multi_dataset_loader import create_stratified_split

splits = create_stratified_split(
    samples=all_samples,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    random_seed=42
)
```

#### 4. Process và save

```python
# Process train split
train_processed = manager.process_and_save(
    samples=splits['train'],
    split='train',
    apply_enhancement=True
)

# Tạo metadata
manager.create_unified_metadata(train_processed, split='train')
```

### Full Processing Script

```bash
# Full processing
python process_all_datasets.py --mode full

# Quick test với subset
python process_all_datasets.py --mode test
```

### Jupyter Notebook

```bash
jupyter notebook multi_dataset_tutorial.ipynb
```

---

## 📊 Output Format

### Processed Files

```
processed_multi_dataset/
├── images/
│   ├── Srinivasan2014_NORMAL_00001_img001.npy
│   ├── Chiu2015_DME_00150_subject001.npy
│   └── ...
├── masks/
│   ├── Chiu2015_DME_00150_subject001.npy
│   └── ...
├── train_metadata.json
├── val_metadata.json
└── test_metadata.json
```

### Metadata Format

```json
[
  {
    "image_path": "processed_multi_dataset/images/Srinivasan2014_AMD_00001.npy",
    "mask_path": null,
    "original_image_path": "datasets/2014_BOE_Srinivasan/train/AMD/img001.jpeg",
    "original_mask_path": null,
    "class_name": "AMD",
    "class_label": 1,
    "has_mask": false,
    "split": "train",
    "dataset": "Srinivasan2014"
  },
  {
    "image_path": "processed_multi_dataset/images/Chiu2015_DME_00100.npy",
    "mask_path": "processed_multi_dataset/masks/Chiu2015_DME_00100.npy",
    "original_image_path": "datasets/2015_BOE_Chiu/images/subj001.png",
    "original_mask_path": "datasets/2015_BOE_Chiu/masks/subj001.png",
    "class_name": "DME",
    "class_label": 2,
    "has_mask": true,
    "split": "train",
    "dataset": "Chiu2015"
  }
]
```

---

## 🎯 Class Mapping

```python
CLASS_MAPPING = {
    'NORMAL': 0,
    'AMD': 1,
    'DME': 2,
    'CNV': 3,      # Chỉ trong OCTDL
    'DRUSEN': 4    # Chỉ trong OCTDL
}
```

**Lưu ý**: Nếu bạn chỉ sử dụng 3 classes (NORMAL, AMD, DME), có thể filter out CNV và DRUSEN.

---

## 💡 Best Practices

### 1. Data Balance

```python
# Kiểm tra class distribution
from collections import Counter

labels = [s['class_label'] for s in all_samples]
distribution = Counter(labels)

print("Class distribution:")
for label, count in sorted(distribution.items()):
    print(f"  Class {label}: {count} ({count/len(all_samples)*100:.1f}%)")
```

### 2. Handling Imbalance

**Option 1**: Weighted sampling
```python
from torch.utils.data import WeightedRandomSampler

class_counts = [distribution[i] for i in range(num_classes)]
class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
sample_weights = [class_weights[label] for label in labels]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)
```

**Option 2**: Oversampling minority classes
```python
# Duplicate samples from minority classes
balanced_samples = []
max_count = max(distribution.values())

for class_label in range(num_classes):
    class_samples = [s for s in all_samples if s['class_label'] == class_label]
    
    # Oversample to match max_count
    while len(class_samples) < max_count:
        class_samples.extend(class_samples[:max_count - len(class_samples)])
    
    balanced_samples.extend(class_samples[:max_count])
```

### 3. Multi-Vendor Handling (RETOUCH)

```python
# Train on 2 vendors, test on 1
train_vendors = ['Cirrus', 'Spectralis']
test_vendor = 'Topcon'

train_samples = [s for s in samples if s.get('vendor') in train_vendors]
test_samples = [s for s in samples if s.get('vendor') == test_vendor]
```

### 4. Memory Management

Khi dataset quá lớn:

```python
# Process theo batch
batch_size = 1000

for i in range(0, len(all_samples), batch_size):
    batch = all_samples[i:i+batch_size]
    processed = manager.process_and_save(batch, split='train')
```

---

## 🔍 Troubleshooting

### Problem 1: Dataset không load được

**Solution**:
- Kiểm tra cấu trúc thư mục
- Kiểm tra file extensions (.jpg, .jpeg, .png, .tif)
- Xem logs để biết file nào bị lỗi

### Problem 2: Mask không match với image

**Solution**:
```python
# Verify mask-image pairs
for sample in samples:
    if sample['has_mask']:
        img_name = Path(sample['image_path']).stem
        mask_name = Path(sample['mask_path']).stem
        
        if img_name != mask_name:
            print(f"Mismatch: {img_name} vs {mask_name}")
```

### Problem 3: Out of Memory khi process

**Solution**:
- Giảm batch size
- Process từng dataset một
- Giảm image_size (512 → 256)

---

## 📈 Expected Results

### Dataset Size Estimates

| Dataset | Train | Val | Test | Total |
|---------|-------|-----|------|-------|
| Srinivasan | ~60K | ~12K | ~12K | ~84K |
| Chiu | ~70 | ~15 | ~15 | ~100 |
| OCTDL | ~70K | ~15K | ~15K | ~100K |
| RETOUCH | ~50 | ~10 | ~10 | ~70 |
| **TOTAL** | ~130K | ~27K | ~27K | ~184K |

### Processing Time

- Preprocessing: ~2-3 images/second
- Full pipeline: ~15-20 hours cho toàn bộ datasets
- Với GPU acceleration: ~5-8 hours

---

## 🔗 Integration với Training

### PyTorch Dataset

```python
import torch
from torch.utils.data import Dataset
import json
import numpy as np

class OCTMultiTaskDataset(Dataset):
    def __init__(self, metadata_path, augmentation=None):
        with open(metadata_path, 'r') as f:
            self.samples = json.load(f)
        self.augmentation = augmentation
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        image = np.load(sample['image_path'])
        
        if sample['has_mask']:
            mask = np.load(sample['mask_path'])
        else:
            mask = np.zeros_like(image, dtype=np.uint8)
        
        if self.augmentation:
            augmented = self.augmentation(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        return {
            'image': torch.from_numpy(image).float().unsqueeze(0),
            'mask': torch.from_numpy(mask).long(),
            'label': torch.tensor(sample['class_label']).long(),
            'has_mask': sample['has_mask']
        }
```

### DataLoader

```python
from torch.utils.data import DataLoader

train_dataset = OCTMultiTaskDataset('processed_data/train_metadata.json')
train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)

for batch in train_loader:
    images = batch['image']  # (B, 1, H, W)
    masks = batch['mask']    # (B, H, W)
    labels = batch['label']  # (B,)
    # Training code...
```

---

## 📚 References

1. Srinivasan et al. (2014). "Fully automated detection of diabetic macular edema..."
2. Chiu et al. (2015). "Kernel regression based segmentation of OCT images..."
3. OCTDL: OCT Disease Large-scale Dataset
4. RETOUCH Challenge: https://retouch.grand-challenge.org/

---

## ✅ Checklist

- [ ] Download tất cả 4 datasets
- [ ] Tổ chức thư mục theo cấu trúc đúng
- [ ] Cài đặt dependencies
- [ ] Chạy quick test
- [ ] Verify dataset statistics
- [ ] Process full datasets
- [ ] Kiểm tra processed files
- [ ] Tạo PyTorch dataset
- [ ] Ready for training!

---

**Good luck với dự án! 🚀**
