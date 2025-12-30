import cv2
import numpy as np
import onnxruntime as ort
import argparse
import os
import time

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
    """
    Compute prototypes for each class in support_dir.
    Structure: support_dir/class_name/images...
    Returns: dict {class_name: prototype_vector}
    """
    print("Computing prototypes...")
    prototypes = {}
    classes = [d for d in os.listdir(support_dir) if os.path.isdir(os.path.join(support_dir, d))]
    
    if not classes:
        print("No classes found in support directory.")
        return {}

    for cls in classes:
        cls_path = os.path.join(support_dir, cls)
        images = [os.path.join(cls_path, img) for img in os.listdir(cls_path) 
                  if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        vectors = []
        for img_path in images:
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            input_tensor = preprocess(img)
            
            # Run inference
            inputs = {ort_session.get_inputs()[0].name: input_tensor}
            embedding = ort_session.run(None, inputs)[0]
            vectors.append(embedding)
            
        if vectors:
            # Mean of support vectors
            mean_vector = np.mean(vectors, axis=0) # (1, D)
            prototypes[cls] = mean_vector
            print(f"Computed prototype for {cls} using {len(vectors)} images.")
    
    return prototypes

def main(args):
    # Load ONNX Model
    print(f"Loading model from {args.model}")
    ort_session = ort.InferenceSession(args.model)
    
    # Compute Prototypes
    prototypes = compute_prototypes(ort_session, args.support_dir)
    if not prototypes:
        print("Error: Could not compute prototypes. Exiting.")
        return
    
    # Prepare Class Names and Prototype Matrix for fast distance calculation
    class_names = list(prototypes.keys())
    proto_matrix = np.concatenate([prototypes[c] for c in class_names], axis=0) # (N, D)
    
    # Start Webcam
    cap = cv2.VideoCapture(0)
    
    print("Starting Inference. Press 'q' to exit.")
    
    prev_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Preprocess Query
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_tensor = preprocess(rgb_frame)
        
        # Inference
        start_inf = time.time()
        inputs = {ort_session.get_inputs()[0].name: input_tensor}
        embedding = ort_session.run(None, inputs)[0] # (1, D)
        inf_time = time.time() - start_inf
        
        # Calculate Distances
        # dist(q, p) = ||q - p||^2
        # We can implement simple broadcasting
        dists = np.linalg.norm(proto_matrix - embedding, axis=1) # (N,)
        
        # Prediction
        min_idx = np.argmin(dists)
        prediction = class_names[min_idx]
        confidence = np.exp(-dists[min_idx]) / np.sum(np.exp(-dists)) # Softmax-ish
        
        # FPS Calculation
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        # Visualization
        color = (0, 255, 0) if "good" in prediction.lower() else (0, 0, 255) # Assuming 'good' class exists
        
        cv2.putText(frame, f"Pred: {prediction}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Conf: {confidence:.2f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Inf: {inf_time*1000:.1f}ms", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Defect Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Real-Time Defect Detection Inference")
    parser.add_argument('--model', type=str, default='models/resnet50_backbone.onnx', help='Path to ONNX model')
    parser.add_argument('--support_dir', type=str, required=True, help='Directory containing support examples (organized by class)')
    
    args = parser.parse_args()
    main(args)
