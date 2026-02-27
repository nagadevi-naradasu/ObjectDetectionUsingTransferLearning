from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import cv2
import numpy as np
import io
from PIL import Image
import os

app = FastAPI(title="Object Detection API", description="API for custom object detection using YOLOv8")

# Attempt to load the fine-tuned model from environment variable or default path
MODEL_PATH = os.getenv("MODEL_PATH", "runs/detect/custom_object_detection/experiment_1/weights/best.pt")

# Fallback chain
if not os.path.exists(MODEL_PATH):
    print(f"Warning: Model not found at {MODEL_PATH}. Trying fallback...")
    MODEL_PATH = "yolov8n.pt"

try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.get("/")
def home():
    return {"message": "Object Detection API is running. Send a POST request to /predict with an image file."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        return JSONResponse(status_code=500, content={"error": "Model not loaded."})
        
    try:
         # Read the uploaded image
         contents = await file.read()
         image = Image.open(io.BytesIO(contents)).convert("RGB")
         img_array = np.array(image)
         
         # Convert RGB to BGR for OpenCV/YOLO processing if needed
         # YOLO expects RGB or BGR depending on the model pipeline, usually RGB is fine for inference
         
         # Run inference
         results = model(img_array)
         
         # Parse the results
         detections = []
         
         for r in results:
             boxes = r.boxes
             for box in boxes:
                 # Extract coordinates
                 x1, y1, x2, y2 = box.xyxy[0].tolist()
                 # Extract confidence
                 conf = float(box.conf[0])
                 # Extract class label ID
                 cls_id = int(box.cls[0])
                 # Get class name
                 cls_name = model.names[cls_id]
                 
                 detections.append({
                     "class": cls_name,
                     "confidence": conf,
                     "bbox": [x1, y1, x2, y2]
                 })
                 
         return JSONResponse(content={"detections": detections})
         
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

if __name__ == "__main__":
    import uvicorn
    # Make sure to run on 0.0.0.0 to be accessible from outside the container
    uvicorn.run(app, host="0.0.0.0", port=8000)
