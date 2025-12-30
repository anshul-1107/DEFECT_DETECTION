import torch
import torch.nn as nn
import torchvision.models as models

class PrototypicalNetwork(nn.Module):
    def __init__(self, backbone_name='resnet50', pretrained=True):
        super(PrototypicalNetwork, self).__init__()
        
        if backbone_name == 'resnet50':
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
            self.backbone.fc = nn.Identity()
            self.feature_dim = 2048
        elif backbone_name == 'resnet18':
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            self.backbone.fc = nn.Identity()
            self.feature_dim = 512
        else:
             # Fallback or other models can be added here
            raise NotImplementedError(f"Backbone {backbone_name} not implemented")
            
    def forward(self, support_images, support_labels, query_images):
        """
        Args:
            support_images: (n_support, C, H, W)
            support_labels: (n_support,)
            query_images: (n_query, C, H, W)
            
        Returns:
            dists: (n_query, n_classes) - Euclidean distances
        """
        # Extract features
        # Flattening happens inside ResNet before the (removed) fc layer usually, 
        # but ResNet50 avgpool output is (Batch, 2048, 1, 1).
        # We need to ensure we get (Batch, feature_dim).
        
        z_support = self.backbone(support_images) # (N*K, 2048)
        z_query = self.backbone(query_images)     # (N*Q, 2048)
        
        # ResNet global average pooling might return (B, 2048).
        # We ensure shapes are correct.
        if len(z_support.shape) > 2:
            z_support = z_support.view(z_support.size(0), -1)
            z_query = z_query.view(z_query.size(0), -1)
            
        # Infer n_way from labels (assuming labels are 0..N-1)
        n_way = len(torch.unique(support_labels))
        
        # Calculate Prototypes
        # Prototype c_k is the mean of support vectors for class k
        prototypes = []
        for i in range(n_way):
            mask = (support_labels == i)
            if mask.sum() > 0:
                proto = z_support[mask].mean(0)
            else:
                 # Handle empty class if necessary (shouldn't happen with proper sampling)
                proto = torch.zeros_like(z_support[0])
            prototypes.append(proto)
            
        prototypes = torch.stack(prototypes) # (N_way, feature_dim)
        
        # Calculate Euclidean Distance
        # dist(x, y) = ||x - y||^2 = ||x||^2 + ||y||^2 - 2<x, y>
        # Or just use torch.cdist
        
        dists = torch.cdist(z_query, prototypes) # (N_query, N_way)
        
        return dists
