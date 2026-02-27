from ultralytics import YOLO
import os

def evaluate_model(model_path="runs/detect/custom_object_detection/experiment_1/weights/best.pt", data_yaml="dataset/coco128/coco128.yaml"):
    """
    Evaluates the trained YOLOv8 model on the validation/test set.
    """
    print(f"Loading trained model from {model_path}...")
    if not os.path.exists(model_path):
         print(f"Error: Model weights not found at {model_path}")
         print("Falling back to pre-trained yolov8n.pt for evaluation demonstration if weights are missing.")
         model_path = 'yolov8n.pt'
         
    model = YOLO(model_path)

    print(f"Evaluating model on dataset defined in {data_yaml}...")
    # Validate the model
    # YOLO automatically calculates mAP@0.5 and mAP@0.5:0.95
    metrics = model.val(data=data_yaml, split='val')  # Ensure 'val' or 'test' subset exists
    
    print("\n--- Evaluation Results ---")
    print(f"mAP@0.5:      {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    
    # Generate visualizations on a few test images
    print("\nGenerating predictions on sample images...")
    
    # We will grab a few images from the val set to infer upon
    # For coco128, images are in dataset/coco128/images/train2017/
    
    # Let's find an image dir
    img_dir = "dataset/coco128/images/train2017"
    if not os.path.exists(img_dir):
        # Fallback if structure differs
        img_dir = "dataset/images/train2017" 
    
    if os.path.exists(img_dir):
        sample_images = [os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))][:3]
        if sample_images:
            # Predict and save
            results = model.predict(source=sample_images, save=True, project="runs/detect", name="eval_predictions")
            print(f"Saved prediction visualizations to runs/detect/eval_predictions")
        else:
             print("No sample images found for visualization.")
    else:
        print(f"Could not find image directory {img_dir} for visualization.")

if __name__ == "__main__":
    data_path = "dataset/coco128/coco128.yaml"
    if not os.path.exists(data_path):
        data_path = "dataset/coco128.yaml"
        if not os.path.exists(data_path):
             data_path = "coco128.yaml"
             
    evaluate_model(data_yaml=data_path)
