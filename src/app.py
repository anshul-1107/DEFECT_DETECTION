import streamlit as st
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from PIL import Image
import src.inference_engine as engine

st.set_page_config(page_title="Defect Detection", layout="wide")

st.title("🏭 Real-Time Industrial Defect Detection")
st.markdown("Few-Shot Learning with ResNet-18")

# Sidebar: Support Set
st.sidebar.header("1. Upload Support Set")
st.sidebar.info("Upload ~5 examples of the 'Defect' you want to detect.")
support_files = st.sidebar.file_uploader(
    "Choose Defect Images", 
    type=['png', 'jpg', 'jpeg'], 
    accept_multiple_files=True
)

# Main Panel: Test Image
st.header("2. Test Query Image")
query_file = st.file_uploader("Upload a Test Image to Check", type=['png', 'jpg', 'jpeg'])

col1, col2 = st.columns(2)

if query_file:
    image = Image.open(query_file)
    col1.image(image, caption="Test Image", use_column_width=True)
    
    if support_files:
        # Run Inference
        with st.spinner("Calculating Defect Probability..."):
            prob, dist = engine.calculate_defect_probability(support_files, query_file)
            
        # Display Results
        col2.metric("Defect Confidence Score", f"{prob*100:.1f}%")
        col2.metric("Feature Distance", f"{dist:.4f}")
        
        if prob > 0.6:
            col2.error("🚨 DEFINITELY DEFECTIVE")
        elif prob > 0.4:
            col2.warning("⚠ POSSIBLE DEFECT")
        else:
            col2.success("✅ LIKELY NORMAL")
            
        # Visualization of Support Set
        with st.expander("View Support Set (Defect Examples)"):
            st.image([Image.open(f) for f in support_files], width=100)
            
    else:
        col2.warning("Please upload Support Set images in the Sidebar to run detection.")
else:
    st.info("Awaiting Test Image...")
