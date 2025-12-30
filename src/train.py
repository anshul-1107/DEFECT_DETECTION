import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import argparse
import os
import time

from src.dataset import EpisodeDataset
from src.model import PrototypicalNetwork

def train(args):
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data Transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Dataset & DataLoader
    dataset = EpisodeDataset(
        root_dir=args.data_dir,
        n_way=args.n_way,
        k_shot=args.k_shot,
        q_query=args.q_query,
        transform=train_transform,
        length=args.steps
    )
    
    dataloader = DataLoader(dataset, batch_size=1, num_workers=args.workers)

    # Model
    model = PrototypicalNetwork(backbone_name=args.backbone, pretrained=True).to(device)
    
    # Optimizer (StepLR is often used in ProtoNets)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    
    criterion = nn.CrossEntropyLoss()

    print(f"Starting training for {args.epochs} epochs...")
    
    # Training Loop
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        
        for i, (support_images, support_labels, query_images, query_labels) in enumerate(dataloader):
            # Remove batch dimension added by DataLoader (since batch_size=1)
            support_images = support_images.squeeze(0).to(device)
            support_labels = support_labels.squeeze(0).to(device)
            query_images = query_images.squeeze(0).to(device)
            query_labels = query_labels.squeeze(0).to(device)
            
            optimizer.zero_grad()
            
            # Forward pass: returns distances
            dists = model(support_images, support_labels, query_images)
            
            # ProtoNet matches query to class with min distance.
            # CrossEntropy expects logits (higher is better). 
            # So we use -dists as logits.
            logits = -dists
            
            loss = criterion(logits, query_labels)
            
            # Backward and optimize
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Accuracy
            _, predicted = torch.max(logits.data, 1)
            correct = (predicted == query_labels).sum().item()
            acc = correct / query_labels.size(0)
            total_acc += acc
            
            if (i+1) % args.log_interval == 0:
                print(f"Epoch [{epoch+1}/{args.epochs}], Step [{i+1}/{len(dataset)}], Loss: {loss.item():.4f}, Acc: {acc:.4f}")
        
        avg_loss = total_loss / len(dataset)
        avg_acc = total_acc / len(dataset)
        print(f"Epoch [{epoch+1}/{args.epochs}] Complete. Avg Loss: {avg_loss:.4f}, Avg Acc: {avg_acc:.4f}")
        
        scheduler.step()
        
        # Save checkpoint
        if (epoch+1) % args.save_interval == 0:
            save_path = os.path.join(args.model_dir, f"protonet_{args.backbone}_epoch_{epoch+1}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Model saved to {save_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Prototypical Network for Defect Detection")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to dataset root')
    parser.add_argument('--backbone', type=str, default='resnet18', help='Backbone architecture (resnet18, resnet50)')
    parser.add_argument('--model_dir', type=str, default='./models', help='Directory to save models')
    parser.add_argument('--n_way', type=int, default=5, help='Number of classes per episode')
    parser.add_argument('--k_shot', type=int, default=5, help='Number of support examples per class')
    parser.add_argument('--q_query', type=int, default=5, help='Number of query examples per class')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--workers', type=int, default=2, help='Number of data loader workers')
    parser.add_argument('--steps', type=int, default=1000, help='Steps per epoch')
    parser.add_argument('--log_interval', type=int, default=10, help='Steps between logging')
    parser.add_argument('--save_interval', type=int, default=10, help='Epochs between saving checkpoints')
    
    args = parser.parse_args()
    
    os.makedirs(args.model_dir, exist_ok=True)
    train(args)
