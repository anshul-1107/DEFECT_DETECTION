import torch
import argparse
import os
from src.model import PrototypicalNetwork

def export_onnx(args):
    device = torch.device('cpu') # Export on CPU usually
    
    # Load Model
    model = PrototypicalNetwork(backbone_name=args.backbone, pretrained=False)
    if args.checkpoint:
        print(f"Loading checkpoint from {args.checkpoint}")
        # Map location cpu needed if trained on gpu
        state_dict = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state_dict)
    
    model.eval()
    
    # We export ONLY the backbone for efficiency.
    # In production, we don't want to re-compute support features every frame.
    # We compute support features once, then only run query (frame) through backbone.
    backbone = model.backbone
    
    # Dummy Input: (Batch, C, H, W)
    dummy_input = torch.randn(1, 3, 224, 224)
    
    output_path = args.output
    
    torch.onnx.export(
        backbone,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    
    print(f"Model backbone exported to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Export Prototypical Network Backbone to ONNX")
    parser.add_argument('--backbone', type=str, default='resnet18', help='Backbone architecture')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to trained .pth checkpoint (optional)')
    parser.add_argument('--output', type=str, default='models/resnet50_backbone.onnx', help='Output ONNX file path')
    
    args = parser.parse_args()
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    export_onnx(args)
