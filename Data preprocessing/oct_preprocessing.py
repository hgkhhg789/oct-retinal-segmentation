"""
OCT Image Preprocessing Pipeline
Dự án: Phân đoạn tổn thương võng mạc từ ảnh OCT bằng Multi-Task U-Net

Chức năng:
- Chuẩn hóa định dạng ảnh (Normalization)
- Enhancement với CLAHE
- Data Augmentation (Rotation, Flip, etc.)
- Dataset preparation cho Multi-Task Learning
"""

import os
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path
from typing import Tuple, Optional, Dict, List
import matplotlib.pyplot as plt
from tqdm import tqdm
import json


class OCTPreprocessor:
    """
    Class xử lý tiền xử lý ảnh OCT cho bài toán Multi-Task Learning
    """
    
    def __init__(self, target_size: Tuple[int, int] = (512, 512)):
        """
        Args:
            target_size: Kích thước ảnh đầu ra (height, width)
        """
        self.target_size = target_size
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Chuẩn hóa ảnh về range [0, 1]
        
        Args:
            image: Ảnh đầu vào (H, W) hoặc (H, W, C)
        
        Returns:
            Ảnh đã chuẩn hóa
        """
        # Chuyển về float32
        image = image.astype(np.float32)
        
        # Normalize về [0, 1]
        if image.max() > 1.0:
            image = image / 255.0
            
        return image
    
    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Áp dụng CLAHE (Contrast Limited Adaptive Histogram Equalization)
        để làm rõ mạch máu và tổn thương mờ
        
        Args:
            image: Ảnh grayscale (H, W) hoặc RGB (H, W, 3)
        
        Returns:
            Ảnh sau khi enhance
        """
        # Đảm bảo ảnh ở định dạng uint8
        if image.dtype == np.float32 or image.dtype == np.float64:
            image = (image * 255).astype(np.uint8)
        
        # Xử lý theo số channels
        if len(image.shape) == 2:
            # Grayscale
            enhanced = self.clahe.apply(image)
        else:
            # RGB - convert to LAB và chỉ enhance channel L
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            
        return enhanced
    
    def resize_image(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple:
        """
        Resize ảnh và mask về kích thước chuẩn
        
        Args:
            image: Ảnh đầu vào
            mask: Mask tổn thương (optional)
        
        Returns:
            Tuple (resized_image, resized_mask) hoặc chỉ resized_image
        """
        image_resized = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
        
        if mask is not None:
            # Dùng INTER_NEAREST cho mask để tránh tạo giá trị trung gian
            mask_resized = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)
            return image_resized, mask_resized
        
        return image_resized
    
    def preprocess_single(self, 
                         image_path: str, 
                         mask_path: Optional[str] = None,
                         apply_enhancement: bool = True) -> Dict:
        """
        Xử lý một ảnh OCT đơn lẻ
        
        Args:
            image_path: Đường dẫn tới ảnh OCT
            mask_path: Đường dẫn tới mask (nếu có)
            apply_enhancement: Có áp dụng CLAHE hay không
        
        Returns:
            Dictionary chứa ảnh và mask đã xử lý
        """
        # Đọc ảnh
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Không thể đọc ảnh: {image_path}")
        
        # Đọc mask nếu có
        mask = None
        if mask_path and os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # Resize
        if mask is not None:
            image, mask = self.resize_image(image, mask)
        else:
            image = self.resize_image(image)
        
        # Apply CLAHE enhancement
        if apply_enhancement:
            image = self.apply_clahe(image)
        
        # Normalize
        image = self.normalize_image(image)
        
        # Chuẩn bị output
        result = {
            'image': image,
            'image_path': image_path
        }
        
        if mask is not None:
            # Binary mask (0 hoặc 1)
            mask = (mask > 127).astype(np.uint8)
            result['mask'] = mask
            result['mask_path'] = mask_path
        
        return result


class OCTAugmentor:
    """
    Class thực hiện Data Augmentation cho ảnh OCT
    """
    
    def __init__(self, image_size: Tuple[int, int] = (512, 512)):
        """
        Args:
            image_size: Kích thước ảnh (height, width)
        """
        self.image_size = image_size
        
    def get_training_augmentation(self) -> A.Compose:
        """
        Pipeline augmentation cho training
        Bao gồm: Rotation, Flip, Brightness/Contrast adjustment
        
        Returns:
            Albumentations Compose object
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
                border_mode=cv2.BORDER_CONSTANT,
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
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            
            # Blur
            A.OneOf([
                A.MotionBlur(blur_limit=5, p=1.0),
                A.GaussianBlur(blur_limit=5, p=1.0),
            ], p=0.3),
            
            # Elastic transformation (quan trọng cho medical imaging)
            A.ElasticTransform(
                alpha=1,
                sigma=50,
                alpha_affine=50,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                mask_value=0,
                p=0.3
            ),
        ])
    
    def get_validation_augmentation(self) -> A.Compose:
        """
        Pipeline cho validation/test (không augmentation, chỉ chuẩn hóa)
        
        Returns:
            Albumentations Compose object
        """
        return A.Compose([
            # Không có augmentation, chỉ đảm bảo format đúng
        ])
    
    def apply_augmentation(self, 
                          image: np.ndarray, 
                          mask: Optional[np.ndarray] = None,
                          augmentation: Optional[A.Compose] = None) -> Dict:
        """
        Áp dụng augmentation lên ảnh và mask
        
        Args:
            image: Ảnh đầu vào (H, W) hoặc (H, W, C)
            mask: Mask segmentation (H, W)
            augmentation: Pipeline augmentation (nếu None, dùng training augmentation)
        
        Returns:
            Dictionary chứa ảnh và mask đã augment
        """
        if augmentation is None:
            augmentation = self.get_training_augmentation()
        
        # Đảm bảo ảnh có 3 channels cho albumentations
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)
        
        # Apply augmentation
        if mask is not None:
            augmented = augmentation(image=image, mask=mask)
            return {
                'image': augmented['image'],
                'mask': augmented['mask']
            }
        else:
            augmented = augmentation(image=image)
            return {
                'image': augmented['image']
            }


class OCTDatasetPreparer:
    """
    Class chuẩn bị dataset cho Multi-Task Learning
    Xử lý cả dữ liệu Classification và Segmentation
    """
    
    def __init__(self, 
                 output_dir: str,
                 image_size: Tuple[int, int] = (512, 512)):
        """
        Args:
            output_dir: Thư mục lưu dữ liệu đã xử lý
            image_size: Kích thước ảnh chuẩn
        """
        self.output_dir = Path(output_dir)
        self.image_size = image_size
        
        # Tạo cấu trúc thư mục
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'images').mkdir(exist_ok=True)
        (self.output_dir / 'masks').mkdir(exist_ok=True)
        
        # Initialize preprocessor và augmentor
        self.preprocessor = OCTPreprocessor(target_size=image_size)
        self.augmentor = OCTAugmentor(image_size=image_size)
        
        # Mapping class labels
        self.class_mapping = {
            'NORMAL': 0,
            'AMD': 1,
            'DME': 2
        }
        
    def process_classification_dataset(self, 
                                       data_dirs: Dict[str, str],
                                       split: str = 'train') -> List[Dict]:
        """
        Xử lý dataset cho Classification task (Srinivasan 2014)
        
        Args:
            data_dirs: Dictionary {class_name: directory_path}
                      Ví dụ: {'NORMAL': 'path/to/normal', 'AMD': 'path/to/amd', ...}
            split: 'train' hoặc 'val'
        
        Returns:
            List các samples đã xử lý
        """
        processed_samples = []
        
        for class_name, class_dir in data_dirs.items():
            if class_name not in self.class_mapping:
                print(f"Warning: Unknown class {class_name}, skipping...")
                continue
            
            class_label = self.class_mapping[class_name]
            image_paths = list(Path(class_dir).glob('*.jpg')) + \
                         list(Path(class_dir).glob('*.jpeg')) + \
                         list(Path(class_dir).glob('*.png'))
            
            print(f"Processing {len(image_paths)} images for class {class_name}...")
            
            for img_path in tqdm(image_paths):
                try:
                    # Preprocess
                    processed = self.preprocessor.preprocess_single(
                        str(img_path), 
                        apply_enhancement=True
                    )
                    
                    # Save processed image
                    output_name = f"{class_name}_{img_path.stem}.npy"
                    output_path = self.output_dir / 'images' / output_name
                    np.save(output_path, processed['image'])
                    
                    # Record sample info
                    sample_info = {
                        'image_path': str(output_path),
                        'original_path': str(img_path),
                        'class_name': class_name,
                        'class_label': class_label,
                        'has_mask': False,
                        'split': split
                    }
                    processed_samples.append(sample_info)
                    
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    continue
        
        return processed_samples
    
    def process_segmentation_dataset(self,
                                     image_dir: str,
                                     mask_dir: str,
                                     class_label: int = 1,  # Default AMD
                                     split: str = 'train') -> List[Dict]:
        """
        Xử lý dataset cho Segmentation task (Chiu 2015)
        
        Args:
            image_dir: Thư mục chứa ảnh OCT
            mask_dir: Thư mục chứa mask tổn thương
            class_label: Label của class (0=NORMAL, 1=AMD, 2=DME)
            split: 'train' hoặc 'val'
        
        Returns:
            List các samples đã xử lý
        """
        processed_samples = []
        
        image_paths = list(Path(image_dir).glob('*.jpg')) + \
                     list(Path(image_dir).glob('*.jpeg')) + \
                     list(Path(image_dir).glob('*.png'))
        
        print(f"Processing {len(image_paths)} images with masks...")
        
        for img_path in tqdm(image_paths):
            # Tìm mask tương ứng
            mask_path = Path(mask_dir) / img_path.name
            
            if not mask_path.exists():
                print(f"Warning: Mask not found for {img_path.name}, skipping...")
                continue
            
            try:
                # Preprocess
                processed = self.preprocessor.preprocess_single(
                    str(img_path),
                    str(mask_path),
                    apply_enhancement=True
                )
                
                # Save processed image and mask
                output_name = f"seg_{img_path.stem}"
                
                img_output_path = self.output_dir / 'images' / f"{output_name}.npy"
                mask_output_path = self.output_dir / 'masks' / f"{output_name}.npy"
                
                np.save(img_output_path, processed['image'])
                np.save(mask_output_path, processed['mask'])
                
                # Record sample info
                sample_info = {
                    'image_path': str(img_output_path),
                    'mask_path': str(mask_output_path),
                    'original_image_path': str(img_path),
                    'original_mask_path': str(mask_path),
                    'class_label': class_label,
                    'has_mask': True,
                    'split': split
                }
                processed_samples.append(sample_info)
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
        
        return processed_samples
    
    def create_metadata(self, samples: List[Dict], filename: str = 'metadata.json'):
        """
        Tạo file metadata JSON chứa thông tin tất cả samples
        
        Args:
            samples: List các sample info
            filename: Tên file output
        """
        metadata_path = self.output_dir / filename
        
        with open(metadata_path, 'w') as f:
            json.dump(samples, f, indent=2)
        
        print(f"Metadata saved to {metadata_path}")
        
        # In thống kê
        total = len(samples)
        with_mask = sum(1 for s in samples if s['has_mask'])
        without_mask = total - with_mask
        
        print(f"\nDataset Statistics:")
        print(f"Total samples: {total}")
        print(f"  - With masks (segmentation): {with_mask}")
        print(f"  - Without masks (classification only): {without_mask}")
        
        # Thống kê theo class
        if with_mask == 0:  # Classification dataset
            class_counts = {}
            for sample in samples:
                class_name = sample['class_name']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
            print("\nClass distribution:")
            for class_name, count in class_counts.items():
                print(f"  - {class_name}: {count}")


def visualize_preprocessing(original_path: str, 
                           preprocessor: OCTPreprocessor,
                           mask_path: Optional[str] = None,
                           save_path: Optional[str] = None):
    """
    Visualize kết quả preprocessing
    
    Args:
        original_path: Đường dẫn ảnh gốc
        preprocessor: OCTPreprocessor instance
        mask_path: Đường dẫn mask (optional)
        save_path: Đường dẫn lưu figure (optional)
    """
    # Đọc ảnh gốc
    original = cv2.imread(original_path, cv2.IMREAD_GRAYSCALE)
    
    # Process
    processed = preprocessor.preprocess_single(
        original_path,
        mask_path,
        apply_enhancement=True
    )
    
    # Visualize
    if mask_path:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        axes[0, 0].imshow(original, cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(processed['image'], cmap='gray')
        axes[0, 1].set_title('Preprocessed (Resized + CLAHE)')
        axes[0, 1].axis('off')
        
        mask_original = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        axes[1, 0].imshow(mask_original, cmap='gray')
        axes[1, 0].set_title('Original Mask')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(processed['mask'], cmap='gray')
        axes[1, 1].set_title('Preprocessed Mask')
        axes[1, 1].axis('off')
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        axes[0].imshow(original, cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(processed['image'], cmap='gray')
        axes[1].set_title('Preprocessed (Resized + CLAHE)')
        axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    
    plt.show()


def main_example():
    """
    Ví dụ sử dụng pipeline
    """
    print("=== OCT Preprocessing Pipeline Example ===\n")
    
    # 1. Khởi tạo
    preprocessor = OCTPreprocessor(target_size=(512, 512))
    augmentor = OCTAugmentor(image_size=(512, 512))
    
    # 2. Chuẩn bị dataset
    output_dir = "/home/claude/processed_oct_data"
    preparer = OCTDatasetPreparer(output_dir, image_size=(512, 512))
    
    print("Pipeline đã sẵn sàng!")
    print("\nCác bước tiếp theo:")
    print("1. Chuẩn bị dữ liệu Srinivasan (Classification):")
    print("   - Tổ chức thư mục theo class: NORMAL/, AMD/, DME/")
    print("   - Gọi: preparer.process_classification_dataset()")
    print("\n2. Chuẩn bị dữ liệu Chiu (Segmentation):")
    print("   - Chuẩn bị thư mục images/ và masks/")
    print("   - Gọi: preparer.process_segmentation_dataset()")
    print("\n3. Tạo metadata:")
    print("   - Gọi: preparer.create_metadata()")
    print("\n4. Training với augmentation:")
    print("   - Dùng augmentor.get_training_augmentation()")


if __name__ == "__main__":
    main_example()
