import os
import random
import torch
from torch.utils.data import Dataset
from PIL import Image
from typing import List, Tuple, Dict

class EpisodeDataset(Dataset):
    """
    Dataset for N-way K-shot learning.
    Each item returned is a full episode containing support and query sets.
    """
    def __init__(self, root_dir: str, n_way: int = 5, k_shot: int = 5, q_query: int = 15, transform=None, length=1000):
        """
        Args:
            root_dir: Path to dataset root (expected structure: root/class/image.png)
            n_way: Number of classes per episode
            k_shot: Number of support examples per class
            q_query: Number of query examples per class
            transform: PyTorch transforms
        """
        self.root_dir = root_dir
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.transform = transform
        
        self.classes = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        self.class_to_images: Dict[str, List[str]] = {}
        
        for cls in self.classes:
            cls_path = os.path.join(root_dir, cls)
            images = [os.path.join(cls_path, img) for img in os.listdir(cls_path) 
                      if img.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            if len(images) >= (k_shot + q_query):
                self.class_to_images[cls] = images
            else:
                print(f"Warning: Class {cls} has fewer than {k_shot + q_query} images. Skipping.")
        
        self.valid_classes = list(self.class_to_images.keys())
        if len(self.valid_classes) < n_way:
            raise ValueError(f"Not enough classes with sufficient images. Need {n_way}, found {len(self.valid_classes)}.")

        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # 1. Select N random classes
        selected_classes = random.sample(self.valid_classes, self.n_way)
        
        support_images = []
        query_images = []
        support_labels = []
        query_labels = []
        
        for i, cls in enumerate(selected_classes):
            # 2. Sample K + Q images for this class
            all_images = self.class_to_images[cls]
            sampled_images = random.sample(all_images, self.k_shot + self.q_query)
            
            support_imgs_path = sampled_images[:self.k_shot]
            query_imgs_path = sampled_images[self.k_shot:]
            
            # Load and transform
            for path in support_imgs_path:
                img = Image.open(path).convert('RGB')
                if self.transform:
                    img = self.transform(img)
                support_images.append(img)
                support_labels.append(i) # Local label 0...(N-1)
                
            for path in query_imgs_path:
                img = Image.open(path).convert('RGB')
                if self.transform:
                    img = self.transform(img)
                query_images.append(img)
                query_labels.append(i)

        # Stack into tensors
        # Output shapes:
        # support: (N * K, C, H, W)
        # query: (N * Q, C, H, W)
        support_images = torch.stack(support_images)
        query_images = torch.stack(query_images)
        support_labels = torch.tensor(support_labels)
        query_labels = torch.tensor(query_labels)
        
        return support_images, support_labels, query_images, query_labels
