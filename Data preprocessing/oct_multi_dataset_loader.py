"""
Multi-Dataset Loader cho OCT Retinal Lesion Segmentation
Hỗ trợ 4 bộ dữ liệu:
1. Srinivasan (2014) - Classification
2. Chiu (2015) - Segmentation 
3. OCTDL - Classification + Segmentation
4. RETOUCH - Multi-disease Segmentation

Author: OCT Project Team
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
from tqdm import tqdm
import shutil

from oct_preprocessing import OCTPreprocessor


class SrinivasanDatasetLoader:
    """
    Loader cho Srinivasan 2014 Dataset (Đã sửa cho cấu trúc Publication_Dataset/.tif)
    """
    
    def __init__(self, dataset_root: str):
        self.dataset_root = Path(dataset_root)
        self.class_mapping = {
            'NORMAL': 0,
            'AMD': 1, 
            'DME': 2
        }
        
    def load_split(self, split: str = 'train') -> List[Dict]:
        """
        Load dữ liệu. Vì dataset gốc không chia train/test sẵn, 
        hàm này sẽ load tất cả và gán split='all' để main.py tự chia sau.
        """
        samples = []
        
        # 1. Xác định thư mục chứa dữ liệu
        # Thử tìm folder Publication_Dataset (cấu trúc phổ biến của bộ này)
        search_root = self.dataset_root / 'Publication_Dataset'
        if not search_root.exists():
            # Nếu không thấy, tìm ngay tại root
            search_root = self.dataset_root

        print(f"DEBUG: Scanning Srinivasan data in: {search_root}")

        if not search_root.exists():
            return []

        # 2. Quét các folder bệnh nhân (AMD1, AMD2, NORMAL1, DME1...)
        for folder_path in search_root.iterdir():
            if not folder_path.is_dir():
                continue

            folder_name = folder_path.name.upper()
            
            # 3. Mapping tên folder (AMD1 -> AMD)
            class_name = None
            if 'AMD' in folder_name: class_name = 'AMD'
            elif 'DME' in folder_name: class_name = 'DME'
            elif 'NORMAL' in folder_name: class_name = 'NORMAL'
            
            if not class_name:
                continue

            # 4. Tìm file .tif đệ quy (rglob) để quét sâu vào TIFFs/8bitTIFFs
            # Dữ liệu của bạn là .tif
            images = list(folder_path.rglob('*.tif')) + \
                     list(folder_path.rglob('*.tiff')) + \
                     list(folder_path.rglob('*.jpg'))  # Phòng hờ

            for img_path in images:
                samples.append({
                    'image_path': str(img_path),
                    'mask_path': None, # Srinivasan là dataset phân loại, không có mask
                    'class_name': class_name,
                    'class_label': self.class_mapping[class_name],
                    'has_mask': False,
                    'split': 'all', # Đánh dấu là all để Stratified Split xử lý sau
                    'dataset': 'Srinivasan2014'
                })
        
        return samples
    
    def get_stats(self) -> Dict:
        """Thống kê dataset"""
        stats = {}
        samples = self.load_split('all')
        
        stats['total'] = len(samples)
        
        # Count per class
        for class_name in self.class_mapping.keys():
            count = sum(1 for s in samples if s['class_name'] == class_name)
            stats[class_name] = count
        
        return stats


class ChiuDatasetLoader:
    """
    Loader cho Chiu 2015 Dataset (Đọc file .mat)    
    
    Cấu trúc file .mat của Chiu thường chứa:
    - 'images': Dữ liệu ảnh OCT (Height, Width, Num_Slices)
    - 'manualFluid1': Mask phân đoạn dịch (nếu có)
    """
    
    def __init__(self, dataset_root: str):
        self.dataset_root = Path(dataset_root)
        self.default_class = 'DME'
        self.class_mapping = {'NORMAL': 0, 'AMD': 1, 'DME': 2}
        
        # Thư mục tạm để lưu ảnh sau khi giải nén từ file .mat
        self.extract_dir = self.dataset_root / 'extracted_data'
        
    def load_split(self, split: str = 'train') -> List[Dict]:
        """
        Load dữ liệu. Nếu chưa giải nén .mat thì giải nén trước.
        """
        # 1. Kiểm tra và giải nén file .mat nếu cần
        if not self.extract_dir.exists():
            self._extract_mat_files()
        else:
            print(f"DEBUG: Found extracted data at {self.extract_dir}, skipping extraction.")

        # 2. Load các file ảnh đã giải nén
        samples = []
        
        # Chiu dataset là toàn bộ DME (theo paper gốc)
        image_dir = self.extract_dir / 'images'
        mask_dir = self.extract_dir / 'masks'
        
        if not image_dir.exists():
            print("Warning: Không tìm thấy thư mục images sau khi extract.")
            return []

        # Lấy danh sách file ảnh
        image_files = list(image_dir.glob('*.png'))
        
        for img_path in image_files:
            mask_path = mask_dir / img_path.name
            
            samples.append({
                'image_path': str(img_path),
                'mask_path': str(mask_path) if mask_path.exists() else None,
                'class_name': self.default_class,
                'class_label': self.class_mapping[self.default_class],
                'has_mask': mask_path.exists(),
                'split': 'all', # Chiu 2015 ít khi chia sẵn train/test
                'dataset': 'Chiu2015'
            })
            
        return samples

    def _extract_mat_files(self):
        """Hàm đọc file .mat và lưu thành ảnh .png"""
        import scipy.io
        import numpy as np
        import cv2
        
        print("DEBUG: Extracting .mat files (First time run only)...")
        
        # Tạo thư mục đầu ra
        (self.extract_dir / 'images').mkdir(parents=True, exist_ok=True)
        (self.extract_dir / 'masks').mkdir(parents=True, exist_ok=True)
        
        mat_files = list(self.dataset_root.glob('*.mat'))
        
        if not mat_files:
            print("ERROR: Không tìm thấy file .mat nào!")
            return

        for mat_path in mat_files:
            subject_name = mat_path.stem # VD: Subject_01
            print(f"  - Processing {subject_name}...")
            
            try:
                # Load file mat
                mat = scipy.io.loadmat(str(mat_path))
                
                # Lấy dữ liệu ảnh (Key thường là 'images')
                if 'images' not in mat:
                    print(f"    Skipping {subject_name}: No 'images' key found.")
                    continue
                    
                images = mat['images'] # Shape: (H, W, N_Slices)
                
                # Lấy dữ liệu mask (Key thường là 'manualFluid1')
                masks = None
                if 'manualFluid1' in mat:
                    masks = mat['manualFluid1'] # Shape: (H, W, N_Slices)
                
                # Duyệt qua từng lát cắt (Slice)
                n_slices = images.shape[-1]
                
                for i in range(n_slices):
                    # 1. Xử lý ảnh
                    img_slice = images[:, :, i]
                    
                    # Normalize về 0-255 để lưu thành ảnh
                    if img_slice.max() > img_slice.min():
                        img_slice = (img_slice - img_slice.min()) / (img_slice.max() - img_slice.min())
                        img_slice = (img_slice * 255).astype(np.uint8)
                    else:
                        img_slice = img_slice.astype(np.uint8)
                        
                    save_name = f"{subject_name}_slice{i:03d}.png"
                    cv2.imwrite(str(self.extract_dir / 'images' / save_name), img_slice)
                    
                    # 2. Xử lý mask (nếu có)
                    if masks is not None:
                        mask_slice = masks[:, :, i]
                        # Mask thường là 0 và 1 (hoặc nan), convert về 0 và 255
                        mask_slice = np.nan_to_num(mask_slice) # Xử lý NaN
                        mask_slice = (mask_slice > 0).astype(np.uint8) * 255
                        
                        # Chỉ lưu mask nếu lát cắt này có bệnh (có pixel trắng)
                        # Hoặc lưu tất cả tùy nhu cầu. Ở đây mình lưu tất cả cho đồng bộ.
                        cv2.imwrite(str(self.extract_dir / 'masks' / save_name), mask_slice)
                        
            except Exception as e:
                print(f"    Error extracting {subject_name}: {e}")

        print("DEBUG: Extraction complete!")

    def get_stats(self) -> Dict:
        """Thống kê dataset"""
        samples = self.load_split('all')
        if not samples:
            return {'error': 'No samples found (Check extracted_data folder)'}
            
        stats = {
            'total': len(samples),
            'with_masks': sum(1 for s in samples if s['has_mask']),
            'class_distribution': {}
        }
        
        # Đếm số lượng theo từng class (Dù Chiu chủ yếu là DME nhưng cứ đếm cho chắc)
        for s in samples:
            cls = s['class_name']
            stats['class_distribution'][cls] = stats['class_distribution'].get(cls, 0) + 1
            
        return stats

class OCTDLDatasetLoader:
    """
    Loader cho OCTDL Dataset (CHỈ LẤY 3 CLASS: NORMAL, AMD, DME)
    """
    
    def __init__(self, dataset_root: str):
        self.dataset_root = Path(dataset_root)
        
        # [QUAN TRỌNG] Chỉ định nghĩa 3 class này. 
        # Các class khác (CNV, DRUSEN, CSR, MH) sẽ tự động bị bỏ qua trong vòng lặp load.
        self.class_mapping = {
            'NORMAL': 0,
            'AMD': 1,
            'DME': 2
        }
        
    def load_split(self, split: str = 'train') -> List[Dict]:
        """
        Load dữ liệu linh hoạt theo nhiều cấu trúc thư mục
        """
        samples = []
        
        # 1. Thử structure chuẩn: images/{class}/
        images_dir = self.dataset_root / 'images'
        if images_dir.exists():
            # print(f"DEBUG: Found 'images' folder inside OCTDL")
            samples.extend(self._load_from_class_dirs(images_dir, split))
        
        # 2. Thử structure split: {split}/{class}/
        split_dir = self.dataset_root / split
        if split_dir.exists():
            # print(f"DEBUG: Found '{split}' folder inside OCTDL")
            samples.extend(self._load_from_class_dirs(split_dir, split))
            
        # 3. Thử Flat structure: {root}/{class}/
        if not samples:
            # print(f"DEBUG: Scanning OCTDL root directory directly...")
            samples.extend(self._load_from_class_dirs(self.dataset_root, split))
        
        return samples
    
    def _load_from_class_dirs(self, base_dir: Path, split: str) -> List[Dict]:
        """Load từ cấu trúc thư mục theo class"""
        samples = []
        
        # Duyệt qua đúng 3 class đã định nghĩa trong self.class_mapping
        for class_name, class_label in self.class_mapping.items():
            
            # Xử lý trường hợp thư mục tên là 'NO' thay vì 'NORMAL' (đặc thù OCTDL)
            target_folder_name = class_name
            if class_name == 'NORMAL' and not (base_dir / 'NORMAL').exists():
                if (base_dir / 'NO').exists():
                    target_folder_name = 'NO'
            
            class_dir = base_dir / target_folder_name
            
            # Nếu không tìm thấy thư mục class này thì bỏ qua
            if not class_dir.exists():
                continue
            
            # Tìm file ảnh
            image_files = list(class_dir.glob('*.jpeg')) + \
                          list(class_dir.glob('*.jpg')) + \
                          list(class_dir.glob('*.png'))
            
            # Nếu không tìm thấy file nào, thử tìm đệ quy
            if not image_files:
                 image_files = list(class_dir.rglob('*.jpg')) + list(class_dir.rglob('*.jpeg'))

            for img_path in image_files:
                mask_path = self._find_mask(img_path)
                
                samples.append({
                    'image_path': str(img_path),
                    'mask_path': str(mask_path) if mask_path else None,
                    'class_name': class_name, 
                    'class_label': class_label,
                    'has_mask': mask_path is not None,
                    'split': split,
                    'dataset': 'OCTDL'
                })
        
        return samples
    
    def _find_mask(self, image_path: Path) -> Optional[Path]:
        """Tìm mask tương ứng với ảnh"""
        masks_dirs = [
            self.dataset_root / 'masks',
            image_path.parent.parent / 'masks',
            self.dataset_root / 'ER' / 'Masks',
        ]
        
        for masks_dir in masks_dirs:
            if not masks_dir.exists(): continue
            
            # OCTDL thường đặt tên mask giống ảnh hoặc thêm suffix
            candidates = [
                masks_dir / image_path.name,
                masks_dir / image_path.with_suffix('.png').name,
                masks_dir / f"{image_path.stem}_mask{image_path.suffix}",
                masks_dir / f"{image_path.stem}_mask.png",
            ]
            
            for candidate in candidates:
                if candidate.exists():
                    return candidate
        return None
    
    def get_stats(self) -> Dict:
        """Thống kê dataset"""
        stats = {}
        samples = self.load_split('all')
        
        if not samples: return {'error': 'No samples found'}
            
        stats['total'] = len(samples)
        stats['with_masks'] = sum(1 for s in samples if s['has_mask'])
        
        for class_name in self.class_mapping.keys():
            count = sum(1 for s in samples if s['class_name'] == class_name)
            if count > 0:
                stats[class_name] = count
        
        return stats


class RETOUCHDatasetLoader:
    """
    Loader cho RETOUCH Dataset (Cấu trúc: Fluid Type -> denoised/masks -> Images)
    """
    
    def __init__(self, dataset_root: str):
        self.dataset_root = Path(dataset_root)
        
        # Dữ liệu chia theo loại dịch (Fluid)
        self.fluid_mapping = {
            'IRF': 1,  # Intraretinal Fluid
            'SRF': 2,  # Subretinal Fluid  
            'PED': 3   # Pigment Epithelial Detachment
        }
        
    def load_split(self, split: str = 'train') -> List[Dict]:
        """
        Load dữ liệu từ các folder IRF, PED, SRF
        """
        samples = []
        
        # Duyệt qua từng loại dịch (IRF, PED, SRF)
        for fluid_name, fluid_label in self.fluid_mapping.items():
            
            # Đường dẫn ảnh và mask
            # Cấu trúc thực tế: root/IRF/denoised/*.tiff
            fluid_dir = self.dataset_root / fluid_name
            image_dir = fluid_dir / 'denoised'
            mask_dir = fluid_dir / 'masks'
            
            if not image_dir.exists():
                print(f"Warning: Không tìm thấy folder ảnh cho {fluid_name} tại {image_dir}")
                continue

            # Tìm file .tiff (Theo kết quả deep scan của bạn toàn bộ là .tiff)
            image_files = list(image_dir.glob('*.tiff')) + list(image_dir.glob('*.tif'))
            
            # print(f"DEBUG: Found {len(image_files)} images in {fluid_name}")

            for img_path in image_files:
                # Tìm file mask tương ứng (Cùng tên file)
                # Ví dụ: denoised/file1.tiff -> masks/file1.tiff
                mask_candidate = mask_dir / img_path.name
                
                # Phân tích tên file để lấy thông tin Vendor và Split
                # Ví dụ: Cirrus_TRAIN001_015.tiff
                filename = img_path.name
                
                # Xác định vendor
                current_vendor = 'Unknown'
                if 'Cirrus' in filename: current_vendor = 'Cirrus'
                elif 'Spectralis' in filename: current_vendor = 'Spectralis'
                elif 'Topcon' in filename: current_vendor = 'Topcon'
                
                # Xác định split (train/test) từ tên file
                # RETOUCH thường ghi rõ TRAIN hoặc TEST trong tên file
                is_test_file = 'TEST' in filename.upper()
                current_split = 'test' if is_test_file else 'train'
                
                # Filter theo split yêu cầu
                if split != 'all' and split != current_split:
                    continue

                samples.append({
                    'image_path': str(img_path),
                    'mask_path': str(mask_candidate) if mask_candidate.exists() else None,
                    'class_name': fluid_name,  # Giữ nguyên tên IRF/SRF để tham khảo
                    'class_label': -1,         # <--- QUAN TRỌNG: Nhãn -1
                    'has_mask': mask_candidate.exists(),
                    'split': current_split,
                    'vendor': current_vendor,
                    'dataset': 'RETOUCH'
                })
        
        return samples
    
    def get_stats(self) -> Dict:
        """Thống kê dataset"""
        samples = self.load_split('all')
        if not samples:
            return {'error': 'No samples found'}

        stats = {
            'total': len(samples),
            'with_masks': sum(1 for s in samples if s['has_mask']),
            'vendors': {},
            'fluids': {}
        }
        
        for s in samples:
            v = s['vendor']
            stats['vendors'][v] = stats['vendors'].get(v, 0) + 1
            
            f = s['class_name']
            stats['fluids'][f] = stats['fluids'].get(f, 0) + 1
            
        return stats


class MultiDatasetManager:
    """
    Manager để xử lý cả 4 datasets cùng lúc
    """
    
    def __init__(self, 
                 srinivasan_root: Optional[str] = None,
                 chiu_root: Optional[str] = None,
                 octdl_root: Optional[str] = None,
                 retouch_root: Optional[str] = None,
                 output_dir: str = './processed_multi_dataset'):
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize loaders
        self.loaders = {}
        
        if srinivasan_root and Path(srinivasan_root).exists():
            self.loaders['Srinivasan2014'] = SrinivasanDatasetLoader(srinivasan_root)
            print(f"✓ Loaded Srinivasan2014 from {srinivasan_root}")
        
        if chiu_root and Path(chiu_root).exists():
            self.loaders['Chiu2015'] = ChiuDatasetLoader(chiu_root)
            print(f"✓ Loaded Chiu2015 from {chiu_root}")
        
        if octdl_root and Path(octdl_root).exists():
            self.loaders['OCTDL'] = OCTDLDatasetLoader(octdl_root)
            print(f"✓ Loaded OCTDL from {octdl_root}")
        
        if retouch_root and Path(retouch_root).exists():
            self.loaders['RETOUCH'] = RETOUCHDatasetLoader(retouch_root)
            print(f"✓ Loaded RETOUCH from {retouch_root}")
        
        if not self.loaders:
            print("Warning: Không có dataset nào được load!")
        
        # Initialize preprocessor
        self.preprocessor = OCTPreprocessor(target_size=(512, 512))
        
    def load_all_datasets(self, split: str = 'train') -> List[Dict]:
        """
        Load tất cả datasets và merge lại
        
        Args:
            split: 'train', 'test', hoặc 'val'
            
        Returns:
            Combined list of all samples
        """
        all_samples = []
        
        for dataset_name, loader in self.loaders.items():
            print(f"\nLoading {dataset_name} - {split} split...")
            
            try:
                samples = loader.load_split(split)
                all_samples.extend(samples)
                print(f"  ✓ Loaded {len(samples)} samples")
            except Exception as e:
                print(f"  ✗ Error loading {dataset_name}: {e}")
        
        print(f"\n✓ Total: {len(all_samples)} samples from {len(self.loaders)} datasets")
        
        return all_samples
    
    def process_and_save(self, 
                        samples: List[Dict],
                        split: str = 'train',
                        apply_enhancement: bool = True) -> List[Dict]:
        """
        Xử lý và lưu tất cả samples
        
        Args:
            samples: List of sample dicts
            split: Split name
            apply_enhancement: Apply CLAHE or not
            
        Returns:
            List of processed sample metadata
        """
        processed_samples = []
        
        # Create output directories
        images_dir = self.output_dir / 'images'
        masks_dir = self.output_dir / 'masks'
        images_dir.mkdir(exist_ok=True)
        masks_dir.mkdir(exist_ok=True)
        
        print(f"\nProcessing {len(samples)} samples...")
        
        for idx, sample in enumerate(tqdm(samples)):
            try:
                # Preprocess
                result = self.preprocessor.preprocess_single(
                    image_path=sample['image_path'],
                    mask_path=sample.get('mask_path'),
                    apply_enhancement=apply_enhancement
                )
                
                # Generate output filename
                dataset_name = sample['dataset']
                class_name = sample['class_name']
                original_name = Path(sample['image_path']).stem
                
                output_name = f"{dataset_name}_{class_name}_{idx:05d}_{original_name}"
                
                # Save image
                img_output_path = images_dir / f"{output_name}.npy"
                np.save(img_output_path, result['image'])
                
                # Save mask if exists
                mask_output_path = None
                if 'mask' in result:
                    mask_output_path = masks_dir / f"{output_name}.npy"
                    np.save(mask_output_path, result['mask'])
                
                # Create processed sample metadata
                processed_sample = {
                    'image_path': str(img_output_path),
                    'mask_path': str(mask_output_path) if mask_output_path else None,
                    'original_image_path': sample['image_path'],
                    'original_mask_path': sample.get('mask_path'),
                    'class_name': class_name,
                    'class_label': sample['class_label'],
                    'has_mask': sample['has_mask'],
                    'split': split,
                    'dataset': dataset_name
                }
                
                # Add vendor info if RETOUCH
                if 'vendor' in sample:
                    processed_sample['vendor'] = sample['vendor']
                
                processed_samples.append(processed_sample)
                
            except Exception as e:
                print(f"\nError processing {sample['image_path']}: {e}")
                continue
        
        print(f"\n✓ Successfully processed {len(processed_samples)}/{len(samples)} samples")
        
        return processed_samples
    
    def create_unified_metadata(self, 
                               processed_samples: List[Dict],
                               split: str = 'train') -> Path:
        """
        Tạo unified metadata file
        
        Args:
            processed_samples: List of processed samples
            split: Split name
            
        Returns:
            Path to metadata file
        """
        metadata_path = self.output_dir / f'{split}_metadata.json'
        
        with open(metadata_path, 'w') as f:
            json.dump(processed_samples, f, indent=2)
        
        # Print statistics
        print(f"\n{'='*60}")
        print(f"METADATA: {metadata_path}")
        print(f"{'='*60}")
        print(f"Total samples: {len(processed_samples)}")
        
        # By dataset
        print("\nBy Dataset:")
        dataset_counts = {}
        for sample in processed_samples:
            ds = sample['dataset']
            dataset_counts[ds] = dataset_counts.get(ds, 0) + 1
        
        for ds, count in sorted(dataset_counts.items()):
            print(f"  - {ds}: {count}")
        
        # By class
        print("\nBy Class:")
        class_counts = {}
        for sample in processed_samples:
            cls = sample['class_name']
            class_counts[cls] = class_counts.get(cls, 0) + 1
        
        for cls, count in sorted(class_counts.items()):
            print(f"  - {cls}: {count}")
        
        # With/without masks
        with_mask = sum(1 for s in processed_samples if s['has_mask'])
        without_mask = len(processed_samples) - with_mask
        
        print(f"\nSegmentation:")
        print(f"  - With masks: {with_mask}")
        print(f"  - Without masks: {without_mask}")
        
        return metadata_path
    
    def get_all_stats(self) -> Dict:
        """Lấy thống kê từ tất cả datasets"""
        all_stats = {}
        
        for dataset_name, loader in self.loaders.items():
            print(f"\n{dataset_name} Statistics:")
            stats = loader.get_stats()
            all_stats[dataset_name] = stats
            print(json.dumps(stats, indent=2))
        
        return all_stats


def create_stratified_split(samples: List[Dict], 
                           train_ratio: float = 0.7,
                           val_ratio: float = 0.15,
                           test_ratio: float = 0.15,
                           random_seed: int = 42) -> Dict[str, List[Dict]]:
    """
    Tạo train/val/test split có stratified theo class
    
    Args:
        samples: List of all samples
        train_ratio: Tỷ lệ train
        val_ratio: Tỷ lệ validation
        test_ratio: Tỷ lệ test
        random_seed: Random seed
        
    Returns:
        Dict {'train': [...], 'val': [...], 'test': [...]}
    """
    import random
    random.seed(random_seed)
    
    # Group by class
    class_groups = {}
    for sample in samples:
        class_label = sample['class_label']
        if class_label not in class_groups:
            class_groups[class_label] = []
        class_groups[class_label].append(sample)
    
    # Split each class
    splits = {'train': [], 'val': [], 'test': []}
    
    for class_label, class_samples in class_groups.items():
        # Shuffle
        random.shuffle(class_samples)
        
        # Calculate split indices
        n = len(class_samples)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        # Split
        splits['train'].extend(class_samples[:train_end])
        splits['val'].extend(class_samples[train_end:val_end])
        splits['test'].extend(class_samples[val_end:])
    
    print(f"\nStratified Split:")
    print(f"  - Train: {len(splits['train'])} samples")
    print(f"  - Val: {len(splits['val'])} samples")
    print(f"  - Test: {len(splits['test'])} samples")
    
    return splits


if __name__ == "__main__":
    print("Multi-Dataset Loader for OCT Ready!")
    print("\nSupported Datasets:")
    print("  1. Srinivasan 2014 - Classification")
    print("  2. Chiu 2015 - Segmentation")
    print("  3. OCTDL - Classification + Segmentation")
    print("  4. RETOUCH - Multi-vendor Segmentation")
