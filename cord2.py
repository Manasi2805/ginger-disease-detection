import os
import shutil
import random

# 1. SETUP PATHS
# Path where your folders (Processed_wilt, etc.) are located
SOURCE_PATH = r'./data/raw_ginger_data'
# Path where you want the final YOLO dataset
DEST_PATH = r'./data/Ginger_YOLO_Dataset'

# 2. DEFINE CLASSES
# Mapping folder names to YOLO Class IDs
MAPPING = {
    'Processed_wilt': 0,
    'Processed_blight': 1,
    'Processed_healthy': 2
}

def setup_yolo_dataset():
    # Create the YOLO directory structure
    for split in ['train', 'val']:
        os.makedirs(os.path.join(DEST_PATH, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(DEST_PATH, 'labels', split), exist_ok=True)

    for folder_name, class_id in MAPPING.items():
        folder_full_path = os.path.join(SOURCE_PATH, folder_name)
        
        if not os.path.exists(folder_full_path):
            print(f"Skipping {folder_name}: Folder not found.")
            continue

        # Get list of all images in this folder
        images = [f for f in os.listdir(folder_full_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(images) # Shuffle for random train/val split

        # Split: 80% Train, 20% Val
        split_idx = int(len(images) * 0.8)
        train_images = images[:split_idx]
        val_images = images[split_idx:]

        def process_files(file_list, split_type):
            for filename in file_list:
                # 1. Copy Image to New Destination
                src_img = os.path.join(folder_full_path, filename)
                dst_img = os.path.join(DEST_PATH, 'images', split_type, filename)
                shutil.copy(src_img, dst_img)

                # 2. Create YOLO Label File (.txt)
                # Format: [class_id] [x_center] [y_center] [width] [height]
                # We use 0.5 0.5 0.8 0.8 (Center box) as a starting point
                label_filename = os.path.splitext(filename)[0] + ".txt"
                label_path = os.path.join(DEST_PATH, 'labels', split_type, label_filename)
                
                with open(label_path, 'w') as f:
                    f.write(f"{class_id} 0.5 0.5 0.8 0.8")

        process_files(train_images, 'train')
        process_files(val_images, 'val')
        print(f"Finished {folder_name}: {len(train_images)} train, {len(val_images)} val.")

    print(f"\nSUCCESS! Dataset ready at: {DEST_PATH}")

if __name__ == "__main__":
    setup_yolo_dataset()