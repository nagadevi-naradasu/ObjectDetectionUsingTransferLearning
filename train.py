from ultralytics import YOLO
import mlflow
import os
import yaml

def train_model(data_yaml="dataset/coco128/coco128.yaml"):
    """
    Trains a YOLOv8 Nano model using parameters from config.yaml.
    """
    # Load configuration
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    t_cfg = config['train']
    a_cfg = config['augmentation']
    l_cfg = config['logging']

    print(f"Starting training process with project: {l_cfg['project']}...")
    
    # Initialize MLflow tracking
    os.environ["MLFLOW_TRACKING_URI"] = l_cfg['mlflow_tracking_uri']
    
    # Load a pre-trained model
    model = YOLO('yolov8n.pt') 

    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=t_cfg['epochs'],
        batch=t_cfg['batch_size'],
        imgsz=t_cfg['img_size'],
        lr0=t_cfg['learning_rate'],
        momentum=t_cfg['momentum'],
        weight_decay=t_cfg['weight_decay'],
        project=l_cfg['project'],
        name=l_cfg['name'],
        # Data Augmentation parameters
        degrees=a_cfg['degrees'],
        translate=a_cfg['translate'],
        scale=a_cfg['scale'],
        shear=a_cfg['shear'],
        flipud=a_cfg['flipud'],
        fliplr=a_cfg['fliplr'],
        mosaic=a_cfg['mosaic'],
        mixup=a_cfg['mixup']
    )
    
    print("Training complete!")
    print(f"Metrics: {results.box.map50} (mAP@0.5), {results.box.map} (mAP@0.5:0.95)")
    return results

if __name__ == "__main__":
    data_path = "dataset/coco128/coco128.yaml"
    if not os.path.exists(data_path):
        data_path = "dataset/coco128.yaml"
        if not os.path.exists(data_path):
            data_path = "coco128.yaml" 
            
    train_model(data_yaml=data_path)
