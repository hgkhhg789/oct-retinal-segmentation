# OCT Retinal Lesion Segmentation - Complete Data Processing Pipeline

## 🎯 Tổng quan Dự án

**Đề tài**: Phân đoạn tổn thương võng mạc từ ảnh OCT bằng mô hình Multi-Task U-Net

**Mục tiêu**: Xây dựng hệ thống AI tự động hóa việc:
1. **Phân đoạn (Segmentation)**: Khoanh vùng tổn thương pixel-wise
2. **Phân loại (Classification)**: Xác định loại bệnh (NORMAL, AMD, DME)

## 📦 Các Module đã Tạo

### 1. Core Preprocessing Module
- **File**: `oct_preprocessing.py`
- **Chức năng**:
  - `OCTPreprocessor`: Resize, CLAHE enhancement, normalization
  - `OCTAugmentor`: Data augmentation cho training
  - `OCTDatasetPreparer`: Chuẩn bị dataset và metadata

### 2. Multi-Dataset Loader Module
- **File**: `oct_multi_dataset_loader.py`
- **Chức năng**:
  - `SrinivasanDatasetLoader`: Load Srinivasan 2014
  - `ChiuDatasetLoader`: Load Chiu 2015
  - `OCTDLDatasetLoader`: Load OCTDL
  - `RETOUCHDatasetLoader`: Load RETOUCH
  - `MultiDatasetManager`: Quản lý tất cả datasets
  - `create_stratified_split`: Tạo train/val/test splits

### 3. Processing Scripts
- **File**: `process_all_datasets.py`
- **Chức năng**: Script tự động xử lý cả 4 datasets

### 4. Test Script
- **File**: `test_preprocessing.py`
- **Chức năng**: Test pipeline với synthetic data

### 5. Documentation
- **File**: `README.md` - Hướng dẫn preprocessing cơ bản
- **File**: `MULTI_DATASET_GUIDE.md` - Hướng dẫn chi tiết cho 4 datasets

### 6. Notebooks
- **File**: `oct_preprocessing_demo.ipynb` - Demo preprocessing cơ bản
- **File**: `multi_dataset_tutorial.ipynb` - Tutorial chi tiết cho 4 datasets

### 7. Configuration
- **File**: `requirements.txt` - Dependencies

---

## 🗂️ Cấu trúc Project Hoàn chỉnh

```
oct_project/
│
├── datasets/                          # Dữ liệu thô (do bạn chuẩn bị)
│   ├── 2014_BOE_Srinivasan/
│   │   ├── train/
│   │   │   ├── NORMAL/
│   │   │   ├── AMD/
│   │   │   └── DME/
│   │   └── test/
│   │
│   ├── 2015_BOE_Chiu/
│   │   ├── images/
│   │   └── masks/
│   │
│   ├── OCTDL/
│   │   └── (various structures)
│   │
│   └── RETOUCH/
│       ├── Cirrus/
│       ├── Spectralis/
│       └── Topcon/
│
├── processed_multi_dataset/          # Dữ liệu đã xử lý (tự động tạo)
│   ├── images/
│   ├── masks/
│   ├── train_metadata.json
│   ├── val_metadata.json
│   └── test_metadata.json
│
├── oct_preprocessing.py              # Core module
├── oct_multi_dataset_loader.py       # Multi-dataset loader
├── process_all_datasets.py           # Processing script
├── test_preprocessing.py             # Test script
│
├── oct_preprocessing_demo.ipynb      # Basic demo
├── multi_dataset_tutorial.ipynb      # Advanced tutorial
│
├── README.md                         # Basic documentation
├── MULTI_DATASET_GUIDE.md           # Comprehensive guide
│
└── requirements.txt                  # Dependencies
```

---

## 🚀 Quick Start Guide

### Bước 1: Setup Environment

```bash
# Clone hoặc tải về project
cd oct_project

# Tạo virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Bước 2: Chuẩn bị Datasets

1. Download 4 datasets:
   - Srinivasan 2014
   - Chiu 2015
   - OCTDL
   - RETOUCH

2. Tổ chức vào thư mục `datasets/` theo cấu trúc đã nêu

### Bước 3: Quick Test

```bash
# Test với synthetic data
python test_preprocessing.py
```

Kết quả:
- `test_preprocessing_result.png` - Visualize preprocessing
- `test_augmentation_result.png` - Visualize augmentation
- `./processed_oct_test/` - Processed dataset mẫu

### Bước 4: Explore với Jupyter

```bash
jupyter notebook multi_dataset_tutorial.ipynb
```

### Bước 5: Full Processing

#### Option A: Sử dụng script

```bash
# Quick test mode (xử lý 10 samples)
python process_all_datasets.py --mode test

# Full processing (tất cả datasets)
python process_all_datasets.py --mode full
```

#### Option B: Sử dụng Python

```python
from oct_multi_dataset_loader import MultiDatasetManager, create_stratified_split

# Initialize
manager = MultiDatasetManager(
    srinivasan_root='./datasets/2014_BOE_Srinivasan',
    chiu_root='./datasets/2015_BOE_Chiu',
    octdl_root='./datasets/OCTDL',
    retouch_root='./datasets/RETOUCH',
    output_dir='./processed_multi_dataset'
)

# Load all
all_samples = manager.load_all_datasets('all')

# Create splits
splits = create_stratified_split(all_samples)

# Process each split
for split_name, samples in splits.items():
    processed = manager.process_and_save(samples, split=split_name)
    manager.create_unified_metadata(processed, split=split_name)
```

---

## 📊 Expected Output

Sau khi hoàn thành xử lý:

```
processed_multi_dataset/
├── images/
│   ├── Srinivasan2014_NORMAL_00001.npy
│   ├── Srinivasan2014_AMD_00002.npy
│   ├── Chiu2015_DME_00100.npy
│   ├── OCTDL_CNV_00500.npy
│   └── RETOUCH_DME_00800.npy
│
├── masks/
│   ├── Chiu2015_DME_00100.npy
│   └── RETOUCH_DME_00800.npy
│
├── train_metadata.json      # ~130K samples
├── val_metadata.json        # ~27K samples
└── test_metadata.json       # ~27K samples
```

---

## 🎓 Các Bước Tiếp Theo

### Phase 1: Data Processing (DONE ✅)
- [x] Core preprocessing pipeline
- [x] Multi-dataset loader
- [x] Data augmentation
- [x] Metadata generation

### Phase 2: Model Development (TODO)
- [ ] Multi-Task U-Net architecture
- [ ] Composite loss function
- [ ] Training pipeline
- [ ] Evaluation metrics

### Phase 3: Training (TODO)
- [ ] Training với augmentation
- [ ] Hyperparameter tuning
- [ ] Cross-validation
- [ ] Model selection

### Phase 4: Evaluation (TODO)
- [ ] Performance metrics (Dice, IoU, Accuracy)
- [ ] Confusion matrix
- [ ] ROC curves
- [ ] Visualization

### Phase 5: Deployment (TODO)
- [ ] Web application (ReactJS + FastAPI)
- [ ] Model optimization
- [ ] API endpoints
- [ ] User interface

---

## 📚 Documentation Guide

### Cho người mới bắt đầu:
1. Đọc `README.md` - Hiểu preprocessing cơ bản
2. Chạy `test_preprocessing.py` - Test pipeline
3. Mở `oct_preprocessing_demo.ipynb` - Học qua ví dụ

### Cho advanced users:
1. Đọc `MULTI_DATASET_GUIDE.md` - Chi tiết về 4 datasets
2. Mở `multi_dataset_tutorial.ipynb` - Tutorial đầy đủ
3. Customize `process_all_datasets.py` - Tùy chỉnh workflow

---

## 🔧 Configuration

### Dataset Paths

Edit trong `process_all_datasets.py`:

```python
DATASET_PATHS = {
    'srinivasan': 'path/to/2014_BOE_Srinivasan',
    'chiu': 'path/to/2015_BOE_Chiu',
    'octdl': 'path/to/OCTDL',
    'retouch': 'path/to/RETOUCH'
}
```

### Processing Parameters

Edit trong code:

```python
# Image size
IMAGE_SIZE = (512, 512)  # Có thể thay đổi thành (256, 256)

# Split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Enhancement
APPLY_CLAHE = True
```

---

## 💡 Tips & Best Practices

### 1. Memory Management
- Xử lý từng dataset một nếu RAM hạn chế
- Giảm batch size khi process
- Sử dụng `num_workers=0` trong notebook

### 2. Data Quality
- Luôn visualize một vài samples sau preprocessing
- Kiểm tra mask-image alignment
- Verify class distribution

### 3. Reproducibility
- Set random seed: `random_seed=42`
- Lưu lại configuration
- Version control cho metadata

### 4. Performance
- Sử dụng SSD cho faster I/O
- Parallel processing khi có thể
- Cache processed data

---

## 🐛 Troubleshooting

### Issue 1: Import Error
```
Solution: pip install -r requirements.txt
```

### Issue 2: Dataset not found
```
Solution: Kiểm tra đường dẫn trong config
          Verify cấu trúc thư mục
```

### Issue 3: Out of Memory
```
Solution: Giảm IMAGE_SIZE
          Process từng split riêng
          Giảm batch size
```

### Issue 4: Mask mismatch
```
Solution: Check file naming convention
          Verify mask format
          Use oct_multi_dataset_loader helpers
```

---

## 📈 Performance Expectations

### Processing Speed
- Preprocessing: 2-3 images/sec (CPU)
- Full pipeline: 15-20 hours cho ~184K images
- With GPU: 5-8 hours

### Storage Requirements
- Raw datasets: ~50-100 GB
- Processed datasets: ~30-50 GB (numpy arrays)
- Metadata: < 10 MB

### Model Training (estimated)
- Single epoch: 30-60 minutes (với GPU)
- Full training: 10-20 epochs
- Total time: 5-20 hours

---

## 🤝 Support & Contact

### Báo lỗi
1. Kiểm tra documentation
2. Xem troubleshooting guide
3. Tạo issue với đầy đủ thông tin:
   - Error message
   - Code snippet
   - Environment info

### Đóng góp
- Fork project
- Create feature branch
- Submit pull request

---

## 📝 License

Project này được phát triển cho mục đích học tập và nghiên cứu.

---

## 🙏 Acknowledgments

### Datasets
- Srinivasan et al. (2014)
- Chiu et al. (2015)
- OCTDL contributors
- RETOUCH Challenge organizers

### Libraries
- PyTorch
- Albumentations
- OpenCV
- NumPy
- Matplotlib

---

## ✅ Final Checklist

Trước khi bắt đầu training:

- [ ] Đã cài đặt tất cả dependencies
- [ ] Đã download và tổ chức 4 datasets
- [ ] Đã chạy test_preprocessing.py thành công
- [ ] Đã xem qua tutorial notebooks
- [ ] Đã process tất cả datasets
- [ ] Đã verify metadata files
- [ ] Đã kiểm tra class distribution
- [ ] Đã visualize một số samples
- [ ] Ready to build Multi-Task U-Net! 🚀

---

**Good luck with your graduation project! 🎓**

*Last updated: 2026-01-27*
