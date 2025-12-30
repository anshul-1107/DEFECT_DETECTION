import os
import numpy as np
from PIL import Image

def create_dummy_dataset(root_dir, n_classes=10, imgs_per_class=20):
    os.makedirs(root_dir, exist_ok=True)
    
    for i in range(n_classes):
        class_name = f"class_{i}"
        class_dir = os.path.join(root_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        # specific color for each class to make them separable
        color = np.random.randint(0, 255, 3)
        
        for j in range(imgs_per_class):
            # Create a 256x256 image with the class color and some noise
            img_np = np.full((256, 256, 3), color, dtype=np.uint8)
            noise = np.random.randint(-20, 20, (256, 256, 3))
            img_np = np.clip(img_np + noise, 0, 255).astype(np.uint8)
            
            img = Image.fromarray(img_np)
            img.save(os.path.join(class_dir, f"img_{j}.png"))
            
    print(f"Created dummy dataset in {root_dir}")

if __name__ == "__main__":
    create_dummy_dataset("data/train", n_classes=5, imgs_per_class=20)
    create_dummy_dataset("data/support", n_classes=5, imgs_per_class=10) # For inference testing
