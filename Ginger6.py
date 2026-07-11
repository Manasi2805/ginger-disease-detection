from ultralytics import YOLO
import torch

def train_fast_accurate_model():
    # 1. Load Nano model (Fastest for CPU)
    model = YOLO('yolo11n.pt') 

    # 2. Speed-Optimized but Accurate Settings
    results = model.train(
        data='ginger_data.yaml', 
        epochs=20,           # Reduced epochs; v11 learns fast
        imgsz=320,           # Lowered from 416 to 320 for 1.5x speed boost on CPU
        batch=32,            # Larger batch size speeds up CPU processing
        device='cpu',        
        patience=5,          # Stop earlier if no progress to save time
        
        # --- SPEED ENHANCEMENTS ---
        cls=1.5,             # Increase weight of classification loss
        cache='ram',         # Use RAM to speed up image loading if you have 8GB+ RAM
        workers=0,
                  # Use more CPU cores for data loading
        optimizer='AdamW',   
        close_mosaic=5,      # Disables mosaic for the last 5 epochs to stabilize fast
        mixup=0.1,
        # --- BALANCED AUGMENTATION ---
        mosaic=0.5,          # Reduced from 1.0 to lower CPU overhead per batch
        augment=True,        
        name='ginger_fast_accurate'
    )
    
    print("Fast training finished. Check runs/detect/ginger_fast_accurate")

if __name__ == "__main__":
    train_fast_accurate_model()