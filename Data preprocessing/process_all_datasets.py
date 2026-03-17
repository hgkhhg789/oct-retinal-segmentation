"""
Example: Xử lý cả 4 bộ dữ liệu OCT
Srinivasan, Chiu, OCTDL, RETOUCH

Workflow:
1. Load tất cả datasets
2. Kiểm tra thống kê
3. Process và save
4. Tạo train/val/test splits
5. Generate metadata
"""

import sys
from pathlib import Path
from oct_multi_dataset_loader import (
    MultiDatasetManager,
    create_stratified_split
)


def main():
    """
    Main workflow để xử lý tất cả 4 datasets
    """
    
    print("="*70)
    print("OCT MULTI-DATASET PROCESSING PIPELINE")
    print("="*70)
    
    # ============================================================
    # BƯỚC 1: Cấu hình đường dẫn datasets
    # ============================================================
    # CẬP NHẬT CÁC ĐƯỜNG DẪN NÀY THEO HỆ THỐNG CỦA BẠN
    
    
    DATASET_PATHS = {
        'srinivasan': r'C:\FPT\Project2\DATA\2014_BOE_Srinivasan',
        'chiu': r'C:\FPT\Project2\DATA\2015_BOE_Chiu', 
        'octdl': r'C:\FPT\Project2\DATA\OCTDL',
        'retouch': r'C:\FPT\Project2\DATA\retouch\retouch'
}
    
    OUTPUT_DIR = './processed_multi_dataset'
    
    # ============================================================
    # BƯỚC 2: Initialize Manager
    # ============================================================
    print("\n[1/5] Initializing Multi-Dataset Manager...")
    
    manager = MultiDatasetManager(
        srinivasan_root=DATASET_PATHS['srinivasan'],
        chiu_root=DATASET_PATHS['chiu'],
        octdl_root=DATASET_PATHS['octdl'],
        retouch_root=DATASET_PATHS['retouch'],
        output_dir=OUTPUT_DIR
    )
    
    if not manager.loaders:
        print("\n⚠ KHÔNG CÓ DATASET NÀO ĐƯỢC TẢI!")
        print("Vui lòng cập nhật đường dẫn trong DATASET_PATHS")
        return
    
    # ============================================================
    # BƯỚC 3: Kiểm tra thống kê raw data
    # ============================================================
    print("\n[2/5] Getting Dataset Statistics...")
    
    all_stats = manager.get_all_stats()
    
    # ============================================================
    # BƯỚC 4: Load tất cả samples
    # ============================================================
    print("\n[3/5] Loading All Datasets...")
    
    all_samples = manager.load_all_datasets(split='all')
    
    if not all_samples:
        print("⚠ Không có samples nào được load!")
        return
    
    # ============================================================
    # BƯỚC 5: Tạo stratified splits
    # ============================================================
    print("\n[4/5] Creating Train/Val/Test Splits...")
    
    splits = create_stratified_split(
        samples=all_samples,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=42
    )
    
    # ============================================================
    # BƯỚC 6: Process và save từng split
    # ============================================================
    print("\n[5/5] Processing and Saving Datasets...")
    
    for split_name, split_samples in splits.items():
        print(f"\n{'='*60}")
        print(f"Processing {split_name.upper()} split...")
        print(f"{'='*60}")
        
        # Process
        processed = manager.process_and_save(
            samples=split_samples,
            split=split_name,
            apply_enhancement=True
        )
        
        # Create metadata
        metadata_path = manager.create_unified_metadata(
            processed_samples=processed,
            split=split_name
        )
        
        print(f"✓ Saved: {metadata_path}")
    
    # ============================================================
    # HOÀN TẤT
    # ============================================================
    print("\n" + "="*70)
    print("✓ PROCESSING COMPLETE!")
    print("="*70)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nGenerated files:")
    print(f"  - {OUTPUT_DIR}/images/")
    print(f"  - {OUTPUT_DIR}/masks/")
    print(f"  - {OUTPUT_DIR}/train_metadata.json")
    print(f"  - {OUTPUT_DIR}/val_metadata.json")
    print(f"  - {OUTPUT_DIR}/test_metadata.json")
    
    print("\n" + "="*70)
    print("NEXT STEPS:")
    print("="*70)
    print("1. Kiểm tra metadata files")
    print("2. Visualize một vài samples để verify")
    print("3. Tạo PyTorch Dataset từ metadata")
    print("4. Train Multi-Task U-Net model")


def quick_test():
    """
    Quick test với synthetic data hoặc subset nhỏ
    """
    print("="*70)
    print("QUICK TEST MODE")
    print("="*70)
    
    # Test với dataset có sẵn (nếu có)
    DATASET_PATHS = {
        'srinivasan': 'path/to/2014_BOE_Srinivasan',
        'chiu': None,  # Skip nếu chưa có
        'octdl': None,
        'retouch': None
    }
    
    manager = MultiDatasetManager(
        srinivasan_root=DATASET_PATHS['srinivasan'],
        output_dir='./quick_test_output'
    )
    
    if manager.loaders:
        print(f"\n✓ Loaded {len(manager.loaders)} dataset(s)")
        
        # Get stats
        manager.get_all_stats()
        
        # Load samples
        samples = manager.load_all_datasets('train')
        
        # Take only first 10 for testing
        if samples:
            test_samples = samples[:10]
            print(f"\nProcessing {len(test_samples)} samples for testing...")
            
            processed = manager.process_and_save(
                samples=test_samples,
                split='test',
                apply_enhancement=True
            )
            
            manager.create_unified_metadata(processed, split='test')
            
            print("\n✓ Quick test complete!")
    else:
        print("\n⚠ No datasets loaded. Please update paths.")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Process multiple OCT datasets'
    )
    parser.add_argument(
        '--mode',
        choices=['full', 'test'],
        default='full',
        help='Processing mode: full or quick test'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'test':
        quick_test()
    else:
        main()
