import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np

class PrototypicalResNet18(nn.Module):
    def __init__(self):
        super(PrototypicalResNet18, self).__init__()
        # Load Pretrained ResNet-18
        self.backbone = models.resnet18(pretrained=True)
        # Remove FC layer to get features
        self.backbone.fc = nn.Identity()
        self.feature_dim = 512
        
    def forward(self, x):
        # x: (B, 3, 224, 224)
        x = self.backbone(x)
        # ResNet18 avgpool output is (B, 512, 1, 1) -> flatten to (B, 512)
        if len(x.shape) > 2:
            x = x.view(x.size(0), -1)
        return x

def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# Global model instance
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = PrototypicalResNet18().to(device)
model.eval()
transform = get_transform()

def load_image(image_file):
    """Load and preprocess an image (from path or file-like object)"""
    img = Image.open(image_file).convert('RGB')
    return transform(img).unsqueeze(0).to(device)

def calculate_defect_probability(support_files, query_file):
    """
    Calculate probability that query_file is a defect, given support_files (examples of defects).
    
    Args:
        support_files: List of file-like objects (defects)
        query_file: File-like object (test image)
        
    Returns:
        prob: float (0.0 to 1.0)
    """
    # 1. Compute Prototype for 'Defect' class from support images
    support_features = []
    for f in support_files:
        img_tensor = load_image(f)
        with torch.no_grad():
            feat = model(img_tensor)
        support_features.append(feat)
        
    if not support_features:
        return 0.0
        
    support_features = torch.cat(support_features, dim=0)
    defect_prototype = support_features.mean(dim=0, keepdim=True) # (1, 512)
    
    # 2. Compute Query Feature
    query_tensor = load_image(query_file)
    with torch.no_grad():
        query_feature = model(query_tensor) # (1, 512)
        
    # 3. Calculate Distance
    # Since we only have 'Defect' samples in the support set (per user prompt: "Support Set (the 5 defect images)"), 
    # we need a reference for 'Normal'. 
    # However, standard ProtoNet requires at least 2 classes.
    # Approach: The user prompt says "use support set (5 defect) and query to calculate defect probability".
    # This implies 1-class classification or distance-thresholding.
    # BUT, typically we compare against Normal vs Defect prototypes.
    # If the user ONLY uploads Defect images, we can only measure "Similarity to Defect".
    # High similarity (low distance) = High Defect Probability.
    
    # We will use a heuristic since we lack a provided 'Normal' support set in the UI flow description:
    # "Support Set (the 5 defect images from my zip)" -> "Probability Score"
    # We can inverse the distance. 
    
    dist = torch.dist(query_feature, defect_prototype).item()
    
    # Scale distance to probability. 
    # This is arbitrary without a negative class, but we'll use a sigmoid-like decay.
    # Closer distance -> Higher probability.
    # Assuming features are normalized-ish, distances might range 0-20.
    # Let's use a soft transformation: prob = exp(-dist)
    
    prob = np.exp(-dist * 0.5) # Tuning factor
    
    return prob, dist
