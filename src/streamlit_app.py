import streamlit as st
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import cv2
import numpy as np
import onnxruntime as ort
import os
import time
from PIL import Image
from src.inference import preprocess, compute_prototypes

# Page Config
st.set_page_config(page_title="Industrial Defect Detection", layout="wide")

st.title("🏭 Real-Time Industrial Defect Detection")
st.markdown("Few-Shot Learning with Prototypical Networks (ResNet-50)")

# Sidebar Configuration
st.sidebar.header("Configuration")
model_path = st.sidebar.text_input("ONNX Model Path", "models/resnet18.onnx")
support_dir = st.sidebar.text_input("Support Set Directory", "data/support")
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5)

# Run Status
run_inference = st.sidebar.checkbox("Start Camera Inference", value=False)

@st.cache_resource
def load_system(model_path, support_dir):
    """
    Load ONNX model and compute prototypes once.
    Cached by Streamlit to avoid reloading.
    """
    if not os.path.exists(model_path):
        return None, None, None, f"Model not found at {model_path}"
    
    if not os.path.exists(support_dir):
        return None, None, None, f"Support directory not found at {support_dir}"

    try:
        session = ort.InferenceSession(model_path)
    except Exception as e:
        return None, None, None, f"Error loading model: {e}"

    with st.spinner("Computing Prototypes from Support Set..."):
        prototypes = compute_prototypes(session, support_dir)
    
    if not prototypes:
        return None, None, None, "No classes found in support directory."
        
    class_names = list(prototypes.keys())
    proto_matrix = np.concatenate([prototypes[c] for c in class_names], axis=0)
    
    return session, proto_matrix, class_names, None

# Main Interface
col1, col2 = st.columns([2, 1])

with col2:
    st.subheader("System Status")
    status_placeholder = st.empty()
    metrics_placeholder = st.empty()

# Load Model
ort_session, proto_matrix, class_names, error_msg = load_system(model_path, support_dir)

if error_msg:
    st.error(error_msg)
    st.stop()
else:
    status_placeholder.success(f"System Ready. Loaded {len(class_names)} classes: {class_names}")

# Inference Loop
if run_inference:
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.error("Could not open webcam.")
    else:
        st_frame = col1.empty()
        
        while run_inference:
            ret, frame = cap.read()
            if not ret:
                st.write("Failed to capture video")
                break
            
            # 1. Preprocess
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_tensor = preprocess(rgb_frame)
            
            # 2. Inference
            start_time = time.time()
            inputs = {ort_session.get_inputs()[0].name: input_tensor}
            embedding = ort_session.run(None, inputs)[0]
            
            # 3. Distance Calculation
            dists = np.linalg.norm(proto_matrix - embedding, axis=1)
            min_idx = np.argmin(dists)
            prediction = class_names[min_idx]
            
            # Softmax
            exps = np.exp(-dists)
            confidence = exps[min_idx] / np.sum(exps)
            
            latency = (time.time() - start_time) * 1000
            
            # 4. Visualization
            # Green for 'good' or 'normal', Red for others
            is_normal = "good" in prediction.lower() or "class_0" in prediction.lower() 
            color = (0, 255, 0) if is_normal else (255, 0, 0)
            
            # Draw on frame
            cv2.rectangle(frame, (0, 0), (300, 120), (0, 0, 0), -1)
            cv2.putText(frame, f"Pred: {prediction}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"Conf: {confidence:.2f}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
            
            # Display in Streamlit
            try:
                st_frame.image(frame, channels="BGR")
            except Exception:
                # Ignore transient errors (e.g. MediaFileStorageError during fast loops)
                pass
            
            # Update Metrics Side Panel
            with metrics_placeholder.container():
                st.metric("Latency", f"{latency:.1f} ms")
                st.metric("FPS", f"{1000/latency:.1f}" if latency > 0 else "N/A")
                if not is_normal:
                    st.warning(f"⚠ Defect Detected: {prediction}")
            
            # Checkbox state might change
            # Rerun loop logic handled by Streamlit re-run on interaction, 
            # but inside 'while' we need to manually break if we want to stop 'cleanly' via UI.
            # Streamlit doesn't support live breaking of a loop easily without repeats.
            # We rely on the user unchecking the box which triggers a re-run.
            time.sleep(0.01)

        cap.release()
else:
    col1.image(np.zeros((480, 640, 3)), caption="Start Inference to view feed", channels="RGB")
