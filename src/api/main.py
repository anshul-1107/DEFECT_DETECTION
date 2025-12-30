from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import cv2
import numpy as np
import onnxruntime as ort
import os
import time
import threading
from src.inference import preprocess, compute_prototypes

app = FastAPI()

# Global State
model_path = "models/resnet50.onnx"
support_dir = "data/support"
ort_session = None
prototypes = {}
proto_matrix = None
class_names = []

# Camera (Simulated Edge Device)
cap = None
lock = threading.Lock()

def load_model_and_prototypes():
    global ort_session, prototypes, proto_matrix, class_names
    print(f"Loading model from {model_path}")
    ort_session = ort.InferenceSession(model_path)
    
    print(f"Computing prototypes from {support_dir}")
    prototypes = compute_prototypes(ort_session, support_dir)
    
    if prototypes:
        class_names = list(prototypes.keys())
        proto_matrix = np.concatenate([prototypes[c] for c in class_names], axis=0)
        print(f"Loaded {len(class_names)} classes: {class_names}")
    else:
        print("Warning: No prototypes found. Inference will be skipped.")

@app.on_event("startup")
async def startup_event():
    load_model_and_prototypes()
    global cap
    # Open camera (0) or use a video file if needed
    cap = cv2.VideoCapture(0)

@app.on_event("shutdown")
async def shutdown_event():
    global cap
    if cap:
        cap.release()

def generate_frames():
    global cap, ort_session, proto_matrix, class_names
    
    while True:
        with lock:
            if cap is None or not cap.isOpened():
                time.sleep(0.1)
                continue
            success, frame = cap.read()
            
        if not success:
            break
            
        # Inference Logic (Same as inference.py but streaming)
        if ort_session and proto_matrix is not None:
            start_time = time.time()
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_tensor = preprocess(rgb_frame)
            
            inputs = {ort_session.get_inputs()[0].name: input_tensor}
            embedding = ort_session.run(None, inputs)[0]
            
            dists = np.linalg.norm(proto_matrix - embedding, axis=1)
            min_idx = np.argmin(dists)
            prediction = class_names[min_idx]
            confidence = np.exp(-dists[min_idx]) / np.sum(np.exp(-dists))
            
            latency = (time.time() - start_time) * 1000
            
            # Annotation
            color = (0, 255, 0) if "good" in prediction.lower() or "class_0" in prediction.lower() else (0, 0, 255)
            # Assuming 'good' or 'class_0' is normal for dummy data context
            
            cv2.putText(frame, f"Pred: {prediction}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"Conf: {confidence:.2f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Lat: {latency:.1f}ms", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/")
async def index():
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Defect Detection Dashboard</title>
        <style>
            body { font-family: sans-serif; text-align: center; background-color: #1a1a1a; color: white; }
            h1 { margin-top: 20px; }
            .container { margin-top: 20px; display: inline-block; border: 2px solid #333; padding: 10px; background: #2a2a2a; border-radius: 8px;}
            img { width: 640px; height: 480px; background-color: #000; }
            .status { margin-top: 10px; color: #aaa; }
        </style>
    </head>
    <body>
        <h1>Industrial Defect Detection</h1>
        <div class="container">
            <img src="/video_feed" alt="Video Feed" />
            <div class="status">Real-Time MJPEG Stream from Edge Device</div>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content, status_code=200)

if __name__ == "__main__":
    import uvicorn
    # In a real deployment, you'd run this with uvicorn src.api.main:app
    uvicorn.run(app, host="0.0.0.0", port=8000)
