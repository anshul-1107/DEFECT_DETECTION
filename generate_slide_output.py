import cv2
import numpy as np
import onnxruntime as ort
import os
import random

def preprocess(image):
    """
    Preprocess image for ResNet-50 (Resize, CenterCrop, Normalize)
    """
    image = cv2.resize(image, (256, 256))
    
    # Center Crop 224x224
    h, w, _ = image.shape
    start_x = w//2 - 112
    start_y = h//2 - 112
    image = image[start_y:start_y+224, start_x:start_x+224]
    
    image = image.astype(np.float32) / 255.0
    
    # Normalize (Mean, Std of ImageNet)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    image = (image - mean) / std
    
    # HWC -> CHW
    image = image.transpose(2, 0, 1)
    
    # Add Batch Dimension
    image = np.expand_dims(image, axis=0)
    
    return image

def compute_prototypes(ort_session, support_dir):
    prototypes = {}
    classes = [d for d in os.listdir(support_dir) if os.path.isdir(os.path.join(support_dir, d))]
    
    for cls in classes:
        cls_path = os.path.join(support_dir, cls)
        images = [os.path.join(cls_path, img) for img in os.listdir(cls_path) 
                  if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        vectors = []
        for img_path in images:
            img = cv2.imread(img_path)
            if img is None: continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            input_tensor = preprocess(img)
            
            inputs = {ort_session.get_inputs()[0].name: input_tensor}
            embedding = ort_session.run(None, inputs)[0]
            vectors.append(embedding)
            
        if vectors:
            mean_vector = np.mean(vectors, axis=0)
            prototypes[cls] = mean_vector
            print(f"Computed prototype for {cls}")
    
    return prototypes

def main():
    model_path = 'models/resnet18.onnx'
    support_dir = 'data/support'
    # Use a specific defect type for demonstration that looks good
    demo_defect_class = 'defect_mouse_bite' 
    query_dir = f'data/train/{demo_defect_class}'
    output_path = '/Users/anshulmathur/.gemini/antigravity/brain/b0e94604-6f1a-4564-8627-d1252374b293/detection_result_slide.png'

    print(f"Loading model from {model_path}")
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return

    ort_session = ort.InferenceSession(model_path)
    
    # Compute Prototypes
    prototypes = compute_prototypes(ort_session, support_dir)
    class_names = list(prototypes.keys())
    proto_matrix = np.concatenate([prototypes[c] for c in class_names], axis=0)
    
    # Pick a random query image
    if not os.path.exists(query_dir):
        print(f"Query dir not found: {query_dir}")
        # Try finding any image in data/train if specific class fails
        query_dir = 'data/train'
        import glob
        all_imgs = glob.glob(f"{query_dir}/**/*.jpg", recursive=True)
        if not all_imgs: 
             print("No images found for query.")
             return
        query_img_path = random.choice(all_imgs)
        # update demo class based on path
        demo_defect_class = os.path.basename(os.path.dirname(query_img_path))
    else:
        images = [os.path.join(query_dir, img) for img in os.listdir(query_dir) if img.lower().endswith('.jpg')]
        if not images:
            print("No images in query class dir")
            return
        query_img_path = random.choice(images)

    print(f"Running inference on {query_img_path}")
    
    # Inference
    original_img = cv2.imread(query_img_path)
    img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    input_tensor = preprocess(img_rgb)
    
    inputs = {ort_session.get_inputs()[0].name: input_tensor}
    embedding = ort_session.run(None, inputs)[0]
    
    dists = np.linalg.norm(proto_matrix - embedding, axis=1)
    min_idx = np.argmin(dists)
    prediction = class_names[min_idx]
    
    # Softmax
    exps = np.exp(-dists)
    confidence = exps[min_idx] / np.sum(exps)
    
    # Draw Result
    # Make it look like a slide asset (cleaner)
    # Resize for visibility if needed, but keeping original resolution is usually fine or max 800px width
    h, w = original_img.shape[:2]
    
    # Draw a nice overlay
    color = (0, 0, 255) # Red for defect
    if "normal" in prediction.lower() or "good" in prediction.lower():
        color = (0, 255, 0)

    # Box at top left
    cv2.rectangle(original_img, (0, 0), (400, 100), (0, 0, 0), -1)
    cv2.putText(original_img, f"DETECTED: {prediction}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(original_img, f"CONFIDENCE: {confidence:.2%}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
    
    cv2.imwrite(output_path, original_img)
    print(f"Saved result to {output_path}")

if __name__ == "__main__":
    main()
