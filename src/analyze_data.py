import os
import cv2
from collections import defaultdict
import numpy as np

def analyze_dataset(root_dir):
    stats = defaultdict(lambda: {'count': 0, 'resolutions': []})
    total_images = 0
    
    print(f"Analyzing dataset in {root_dir}")
    print("-" * 30)
    
    # Walk through directory
    for root, dirs, files in os.walk(root_dir):
        # Infer class name from directory structure
        # Assuming structure: root/class_name/image.png or root/train/class_name/image.png
        
        rel_path = os.path.relpath(root, root_dir)
        if rel_path == '.':
            continue
            
        valid_images = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
        
        if valid_images:
            # Current directory contains images, treat it as a class or subset
            count = len(valid_images)
            total_images += count
            
            # Check resolution of Sample 5 images
            sample_res = []
            for img_name in valid_images[:5]:
                try:
                    img_path = os.path.join(root, img_name)
                    img = cv2.imread(img_path)
                    if img is not None:
                        h, w = img.shape[:2]
                        sample_res.append(f"{w}x{h}")
                except Exception as e:
                    pass
            
            stats[rel_path]['count'] = count
            stats[rel_path]['resolutions'] = list(set(sample_res))
            
    # Output MD summary
    summary_lines = []
    summary_lines.append("# Dataset Summary")
    summary_lines.append(f"\nTotal Images: {total_images}")
    summary_lines.append("\n## Structure & Distribution")
    summary_lines.append("| Directory/Class | Count | Resolutions |")
    summary_lines.append("| --- | --- | --- |")
    
    for cls, info in sorted(stats.items()):
        res_str = ", ".join(info['resolutions'])
        summary_lines.append(f"| {cls} | {info['count']} | {res_str} |")
        
    summary_content = "\n".join(summary_lines)
    
    with open("data_summary.md", "w") as f:
        f.write(summary_content)
        
    print(summary_content)

if __name__ == "__main__":
    analyze_dataset("data")
