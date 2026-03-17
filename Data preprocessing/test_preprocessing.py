"""
Quick Test Script - OCT Preprocessing Pipeline
Kiểm tra nhanh các chức năng cơ bản của pipeline
"""

import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt

from oct_preprocessing import (
    OCTPreprocessor,
    OCTAugmentor,
    OCTDatasetPreparer
)


def create_synthetic_oct_image(size=(496, 512)):
    """
    Tạo ảnh OCT giả lập để test
    Mô phỏng cấu trúc lớp võng mạc
    """
    image = np.zeros(size, dtype=np.uint8)
    
    # Tạo các lớp võng mạc (horizontal layers)
    layer_positions = [100, 150, 200, 300, 350]
    
    for y_pos in layer_positions:
        # Main layer line
        cv2.line(image, (0, y_pos), (size[1], y_pos), 200, 2)
        
        # Add some texture
        noise = np.random.randint(0, 50, size=(20, size[1]), dtype=np.uint8)
        y_start = max(0, y_pos - 10)
        y_end = min(size[0], y_pos + 10)
        if y_end - y_start == 20:
            image[y_start:y_end, :] += noise
    
    # Add some "lesions" (bright spots)
    num_lesions = np.random.randint(3, 8)
    for _ in range(num_lesions):
        x = np.random.randint(50, size[1] - 50)
        y = np.random.randint(50, size[0] - 50)
        radius = np.random.randint(10, 30)
        cv2.circle(image, (x, y), radius, 255, -1)
    
    # Add noise
    noise = np.random.normal(0, 10, size).astype(np.uint8)
    image = cv2.add(image, noise)
    
    return image


def create_synthetic_mask(size=(496, 512), num_lesions=3):
    """
    Tạo mask giả lập cho segmentation
    """
    mask = np.zeros(size, dtype=np.uint8)
    
    for _ in range(num_lesions):
        x = np.random.randint(50, size[1] - 50)
        y = np.random.randint(50, size[0] - 50)
        radius = np.random.randint(15, 35)
        cv2.circle(mask, (x, y), radius, 255, -1)
    
    return mask


def test_preprocessor():
    """Test OCTPreprocessor"""
    print("\n" + "="*60)
    print("TEST 1: OCTPreprocessor")
    print("="*60)
    
    # Tạo test data
    test_dir = Path("./test_data")
    test_dir.mkdir(exist_ok=True)
    
    # Tạo synthetic image
    test_image = create_synthetic_oct_image()
    test_mask = create_synthetic_mask()
    
    # Save
    image_path = test_dir / "test_oct.png"
    mask_path = test_dir / "test_mask.png"
    cv2.imwrite(str(image_path), test_image)
    cv2.imwrite(str(mask_path), test_mask)
    
    print(f"✓ Created synthetic OCT image: {test_image.shape}")
    
    # Test preprocessing
    preprocessor = OCTPreprocessor(target_size=(512, 512))
    
    # Without mask
    result1 = preprocessor.preprocess_single(str(image_path), apply_enhancement=True)
    print(f"✓ Preprocessed without mask: {result1['image'].shape}")
    print(f"  - Value range: [{result1['image'].min():.3f}, {result1['image'].max():.3f}]")
    
    # With mask
    result2 = preprocessor.preprocess_single(
        str(image_path), 
        str(mask_path),
        apply_enhancement=True
    )
    print(f"✓ Preprocessed with mask: {result2['image'].shape}, {result2['mask'].shape}")
    print(f"  - Mask values: {np.unique(result2['mask'])}")
    
    # Visualize
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0, 0].imshow(test_image, cmap='gray')
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(preprocessor.apply_clahe(test_image), cmap='gray')
    axes[0, 1].set_title('After CLAHE')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(result1['image'], cmap='gray')
    axes[0, 2].set_title('Preprocessed (Resized + CLAHE)')
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(test_mask, cmap='gray')
    axes[1, 0].set_title('Original Mask')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(result2['mask'], cmap='gray')
    axes[1, 1].set_title('Preprocessed Mask')
    axes[1, 1].axis('off')
    
    # Overlay
    overlay = result2['image'].copy()
    overlay[result2['mask'] > 0] = 1.0
    axes[1, 2].imshow(overlay, cmap='gray')
    axes[1, 2].set_title('Image + Mask Overlay')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('./test_preprocessing_result.png', dpi=150, bbox_inches='tight')
    print("✓ Visualization saved: test_preprocessing_result.png")
    plt.close()
    
    return True


def test_augmentor():
    """Test OCTAugmentor"""
    print("\n" + "="*60)
    print("TEST 2: OCTAugmentor")
    print("="*60)
    
    # Load test image
    test_dir = Path("./test_data")
    image_path = test_dir / "test_oct.png"
    mask_path = test_dir / "test_mask.png"
    
    # Preprocess
    preprocessor = OCTPreprocessor(target_size=(512, 512))
    processed = preprocessor.preprocess_single(
        str(image_path),
        str(mask_path),
        apply_enhancement=True
    )
    
    # Test augmentation
    augmentor = OCTAugmentor(image_size=(512, 512))
    train_aug = augmentor.get_training_augmentation()
    
    print("✓ Created augmentation pipeline")
    
    # Generate multiple augmented versions
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()
    
    for i in range(12):
        augmented = augmentor.apply_augmentation(
            image=processed['image'],
            mask=processed['mask'],
            augmentation=train_aug
        )
        
        # Overlay mask on image
        overlay = augmented['image'][:, :, 0].copy()
        overlay[augmented['mask'] > 0] = 1.0
        
        axes[i].imshow(overlay, cmap='gray')
        axes[i].set_title(f'Augmentation {i+1}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('./test_augmentation_result.png', dpi=150, bbox_inches='tight')
    print("✓ Generated 12 augmented versions")
    print("✓ Visualization saved: test_augmentation_result.png")
    plt.close()
    
    return True


def test_dataset_preparer():
    """Test OCTDatasetPreparer"""
    print("\n" + "="*60)
    print("TEST 3: OCTDatasetPreparer")
    print("="*60)
    
    # Setup
    output_dir = "./processed_oct_test"
    preparer = OCTDatasetPreparer(output_dir, image_size=(512, 512))
    
    # Create synthetic dataset structure
    test_data_root = Path("./test_dataset")
    
    # Classification structure
    class_dirs = {
        'NORMAL': test_data_root / 'classification' / 'NORMAL',
        'AMD': test_data_root / 'classification' / 'AMD',
        'DME': test_data_root / 'classification' / 'DME'
    }
    
    for class_name, class_dir in class_dirs.items():
        class_dir.mkdir(parents=True, exist_ok=True)
        
        # Create 5 synthetic images per class
        for i in range(5):
            img = create_synthetic_oct_image()
            img_path = class_dir / f"{class_name.lower()}_{i:03d}.png"
            cv2.imwrite(str(img_path), img)
    
    print("✓ Created synthetic classification dataset (3 classes × 5 images)")
    
    # Process classification dataset
    samples = preparer.process_classification_dataset(
        data_dirs={k: str(v) for k, v in class_dirs.items()},
        split='train'
    )
    
    print(f"✓ Processed {len(samples)} samples")
    
    # Create metadata
    preparer.create_metadata(samples, filename='test_metadata.json')
    
    # Segmentation structure
    seg_image_dir = test_data_root / 'segmentation' / 'images'
    seg_mask_dir = test_data_root / 'segmentation' / 'masks'
    seg_image_dir.mkdir(parents=True, exist_ok=True)
    seg_mask_dir.mkdir(parents=True, exist_ok=True)
    
    # Create 5 image-mask pairs
    for i in range(5):
        img = create_synthetic_oct_image()
        mask = create_synthetic_mask()
        
        img_path = seg_image_dir / f"seg_{i:03d}.png"
        mask_path = seg_mask_dir / f"seg_{i:03d}.png"
        
        cv2.imwrite(str(img_path), img)
        cv2.imwrite(str(mask_path), mask)
    
    print("✓ Created synthetic segmentation dataset (5 image-mask pairs)")
    
    # Process segmentation dataset
    seg_samples = preparer.process_segmentation_dataset(
        image_dir=str(seg_image_dir),
        mask_dir=str(seg_mask_dir),
        class_label=1,  # AMD
        split='train'
    )
    
    print(f"✓ Processed {len(seg_samples)} segmentation samples")
    
    # Create combined metadata
    all_samples = samples + seg_samples
    preparer.create_metadata(all_samples, filename='combined_test_metadata.json')
    
    return True


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("OCT PREPROCESSING PIPELINE - QUICK TEST")
    print("="*60)
    
    try:
        # Test 1: Preprocessor
        test_preprocessor()
        
        # Test 2: Augmentor
        test_augmentor()
        
        # Test 3: Dataset Preparer
        test_dataset_preparer()
        
        print("\n" + "="*60)
        print("✓ ALL TESTS PASSED!")
        print("="*60)
        print("\nGenerated files:")
        print("  - test_preprocessing_result.png")
        print("  - test_augmentation_result.png")
        print("  - ./processed_oct_test/ (processed dataset)")
        print("  - ./test_dataset/ (synthetic raw dataset)")
        print("\nPipeline is ready to use with real OCT data!")
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
