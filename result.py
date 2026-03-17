import torch
import json
import matplotlib.pyplot as plt
import os

def inspect_checkpoint(file_path):
    if not os.path.exists(file_path):
        print(f"❌ File không tồn tại: {file_path}")
        return

    print(f"\n{'='*50}")
    print(f"ĐANG ĐỌC CHECKPOINT: {file_path}")
    print(f"{'='*50}")

    try:
        # Load checkpoint lên CPU (để không cần GPU vẫn xem được)
        checkpoint = torch.load(file_path, map_location=torch.device('cpu'))
        
        # 1. Thông tin cơ bản
        epoch = checkpoint.get('epoch', 'N/A')
        print(f"\n📌 Epoch hiện tại: {epoch}")
        
        best_dice = checkpoint.get('best_dice', 'N/A')
        best_acc = checkpoint.get('best_acc', 'N/A')
        print(f"🏆 Best Dice Score (tính đến lúc save): {best_dice:.4f}" if isinstance(best_dice, float) else f"🏆 Best Dice: {best_dice}")
        print(f"🏆 Best Accuracy (tính đến lúc save):   {best_acc:.4f}" if isinstance(best_acc, float) else f"🏆 Best Acc: {best_acc}")

        # 2. Metrics của Epoch đó (Validation)
        if 'metrics' in checkpoint:
            m = checkpoint['metrics']
            print("\n📊 Metrics của checkpoint này (Validation):")
            print(f"   - Loss:      {m.get('loss', 'N/A'):.4f}")
            print(f"   - Dice:      {m.get('dice', 'N/A'):.4f}")
            print(f"   - Accuracy:  {m.get('accuracy', 'N/A'):.4f}")
            
            # Nếu có chi tiết segmentation/classification
            if 'results' in m:
                print(f"   - Mean IoU:  {m['results']['segmentation']['mean_iou']:.4f}")
                print(f"   - Macro F1:  {m['results']['classification']['f1_macro']:.4f}")

        # 3. Lịch sử huấn luyện (History)
        if 'history' in checkpoint:
            hist = checkpoint['history']
            epochs_trained = len(hist['train_loss'])
            print(f"\n📈 Lịch sử Training ({epochs_trained} epochs đã chạy):")
            
            # In 5 epoch cuối cùng
            print("   5 Epoch cuối cùng:")
            for i in range(max(0, epochs_trained - 5), epochs_trained):
                t_loss = hist['train_loss'][i]
                v_loss = hist['val_loss'][i]
                v_dice = hist['val_dice'][i]
                print(f"   - Ep {i}: Train Loss={t_loss:.4f} | Val Loss={v_loss:.4f} | Val Dice={v_dice:.4f}")

            return hist
        else:
            print("\n⚠ Không tìm thấy lịch sử training trong checkpoint.")
            return None

    except Exception as e:
        print(f"\n❌ Lỗi khi đọc file: {e}")
        return None

def plot_history_from_checkpoint(history):
    """Vẽ lại biểu đồ từ history đã load"""
    if not history: return

    epochs = range(len(history['train_loss']))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss
    axes[0].plot(epochs, history['train_loss'], label='Train')
    axes[0].plot(epochs, history['val_loss'], label='Val')
    axes[0].set_title('Loss')
    axes[0].legend()
    axes[0].grid(True)

    # Dice
    axes[1].plot(epochs, history['train_dice'], label='Train')
    axes[1].plot(epochs, history['val_dice'], label='Val')
    axes[1].set_title('Dice Score')
    axes[1].legend()
    axes[1].grid(True)

    # Accuracy
    axes[2].plot(epochs, history['train_acc'], label='Train')
    axes[2].plot(epochs, history['val_acc'], label='Val')
    axes[2].set_title('Classification Accuracy')
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.show()

# =========================================================
# CHẠY THỬ
# =========================================================
if __name__ == "__main__":
    # Thay đường dẫn file .pth của bạn vào đây
    CHECKPOINT_PATH = "./checkpoints/best_model.pth" 
    # Hoặc: "./checkpoints/checkpoint_epoch_9.pth"
    
    history = inspect_checkpoint(CHECKPOINT_PATH)
    
    # Nếu muốn vẽ biểu đồ ngay
    if history:
        # Uncomment dòng dưới nếu muốn hiện biểu đồ
        # plot_history_from_checkpoint(history)
        pass