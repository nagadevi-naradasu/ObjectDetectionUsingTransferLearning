# Custom Object Detection System

This repository contains a complete, production-ready custom object detection system. It employs transfer learning by fine-tuning a state-of-the-art YOLOv8 model on a custom dataset. The project encompasses the entire machine learning lifecycle: data acquisition, preprocessing, model training, evaluation, and deployment as a containerized REST API.

## Features

- **Automated Data Pipeline**: Script to download and prepare a YOLO-formatted dataset.
- **Transfer Learning**: Fine-tunes a pre-trained `yolov8n.pt` (Nano) model.
- **Data Augmentation**: Utilizes native YOLO augmentations (mosaic, mixup, flips, scaling).
- **Evaluation Metrics**: Calculates standard metrics including `mAP@0.5` and `mAP@0.5:0.95`.
- **Inference REST API**: Exposes the model via a FastAPI endpoint for immediate use.
- **Containerized**: Fully Dockerized for reproducibility and easy deployment.
- **One-Command Automation**: Uses a `submission.yml` to define the execution steps.

## Project Structure

```
.
├── api.py               # FastAPI application for inference
├── Dockerfile           # Docker configuration for deployment
├── evaluate.py          # Script to evaluate model on test data
├── METHODOLOGY.md       # Detailed explanation of dataset, model, and metrics
├── prepare_data.py      # Script to download and extract dataset
├── README.md            # This file
├── requirements.txt     # Python dependencies
├── submission.yml       # Automation steps defining the full pipeline
└── train.py             # Script to fine-tune the YOLO model
```

## Setup & Running Locally

### Prerequisites

- Python 3.9+
- Docker (optional, but required for containerized deployment)

### 1. Automated Execution (Recommended)

You can run the entire pipeline manually step-by-step by following the commands defined in the `submission.yml` file:

```bash
pip install -r requirements.txt
python prepare_data.py
python train.py
python evaluate.py
docker build -t custom-object-detection-api .
docker run -d -p 8000:8000 --name object_detection_container custom-object-detection-api
```

### 2. Manual Setup

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare Data:**
   ```bash
   python prepare_data.py
   ```
   *Note: This downloads a sample public COCO128 dataset formatted for YOLO to demonstrate functionality without requiring private API keys.*

3. **Train Model:**
   ```bash
   python train.py
   ```
   *This will fine-tune the model. Training artifacts (weights, logs, plots) will be saved in the `runs/detect/experiment_x/` directory.*

4. **Evaluate Model:**
   ```bash
   python evaluate.py
   ```
   *This outputs `mAP` metrics to the console and generates prediction visualizations in `runs/detect/eval_predictions`.*

5. **Run Inference API Locally:**
   ```bash
   uvicorn api:app --host 0.0.0.0 --port 8000
   ```

## API Usage

Once the API is running (either locally or via Docker), you can test inference by sending a `POST` request with an image file.

**Endpoint:** `POST http://localhost:8000/predict`

**Using curl:**
```bash
curl -X POST -F "file=@path_to_your_image.jpg" http://localhost:8000/predict
```

**Response Format:**
```json
{
  "detections": [
    {
      "class": "car",
      "confidence": 0.92,
      "bbox": [100.5, 200.2, 350.8, 400.1]
    }
  ]
}
```

## Methodology

Detailed information on the rationale behind dataset selection, model architecture, training configuration, and performance analysis can be found in `METHODOLOGY.md`.
