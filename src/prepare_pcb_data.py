import os
import shutil
import random

def restructure_dataset(source_root, target_root):
    # Mapping: source_subdir -> class_name
    # PCB_USED -> normal
    # images/Type -> defect_Type
    
    mapping = {
        'PCB_USED': 'normal',
        'images/Missing_hole': 'defect_missing_hole',
        'images/Mouse_bite': 'defect_mouse_bite',
        'images/Open_circuit': 'defect_open_circuit',
        'images/Short': 'defect_short',
        'images/Spur': 'defect_spur',
        'images/Spurious_copper': 'defect_spurious_copper'
    }
    
    # Clean target
    if os.path.exists(target_root):
        shutil.rmtree(target_root)
    os.makedirs(target_root, exist_ok=True)
    
    train_dir = os.path.join(target_root, 'train')
    support_dir = os.path.join(target_root, 'support')
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(support_dir, exist_ok=True)
    
    for relative_path, class_name in mapping.items():
        src_path = os.path.join(source_root, relative_path)
        if not os.path.exists(src_path):
            print(f"Skipping {src_path} (not found)")
            continue
            
        images = [f for f in os.listdir(src_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(images)
        
        # Split: 5 for Support, rest for Train (or minimal 5 train)
        # N-way K-shot needs support+query for training episodes.
        # If we inference with 5 support, we put 5 in 'support' dir.
        # The rest go to 'train' to train the backbone.
        
        split_idx = 5
        if len(images) < 10:
             # PCB_USED has only 10 images. 
             # We might need them for both support and query in training?
             # Let's put 5 in support, 5 in train.
             pass
             
        support_imgs = images[:split_idx]
        train_imgs = images[split_idx:]
        
        # Copy to Support
        cls_sup_dir = os.path.join(support_dir, class_name)
        os.makedirs(cls_sup_dir, exist_ok=True)
        for img in support_imgs:
            shutil.copy(os.path.join(src_path, img), os.path.join(cls_sup_dir, img))
            
        # Copy to Train
        cls_train_dir = os.path.join(train_dir, class_name)
        os.makedirs(cls_train_dir, exist_ok=True)
        for img in train_imgs:
            shutil.copy(os.path.join(src_path, img), os.path.join(cls_train_dir, img))
            
    print(f"Dataset restructured in {target_root}")

if __name__ == "__main__":
    restructure_dataset("data/new_dataset/PCB_DATASET", "data_real")
