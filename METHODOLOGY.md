# Methodology

## Dataset Choice & Rationale
We selected a standard YOLO-formatted dataset representing real-world object detection bounding box inputs (like COCO128 for demonstration). This minimizes environment setup errors associated with requiring custom API keys while simulating the structure, layout, and augmentation pipeline of a custom dataset. The dataset includes multiple classes and contains standard labels in YOLO format (`class x_center y_center width height`).

The images used for training represent various environments, helping to achieve generalization. They are split into standard `train` and `val` sets directly in the YAML configuration to guarantee that testing and evaluation metrics are computed fairly on isolated unseen data.

## Model Selection
### Ultralytics YOLOv8 Nano
The `yolov8n.pt` architecture was chosen for several practical and performance-driven reasons:
1. **Transfer Learning**: It's highly optimized for fine-tuning pre-existing weights to custom domains rapidly. The object detection heads dynamically adjust to new bounding box priors and class numbers based on `data.yaml`.
2. **Speed-Accuracy Tradeoff**: It provides extremely fast real-time inference capability, which is a massive advantage when deploying models to edge devices or building REST APIs.
3. **Built-in Augmentation Strategy**: YOLOv8 natively handles strong data augmentation like mosaic layouts, HSV hue shifts, scaling, flipping, and affine transforms during training iterations without requiring a bulky custom PyTorch `Dataset` class, enhancing generalizability out-of-the-box.
4. **Reproducibility**: The Ultralytics library allows straightforward scripting (as seen in `train.py`) with unified arguments for epochs, batch sizes, and logging systems.

## Data Augmentation Strategy
During the fine-tuning process, the model is exposed to rigorous, integrated augmentations to simulate different variations:
- **Spatial transformations**: Random translation (`0.1`), scaling (`0.5`), left-right flipping (`0.5`), and mosaic merging (`1.0`).
- **Photometric transforms**: Brightness and contrast shifts applied internally by the YOLO dataloader to combat overfitting.
By using these techniques, the network learns to identify objects independent of their location, scale, or lighting condition depicted in our training dataset.

## Final Evaluation Metrics Analysis
The evaluation loop (`evaluate.py`) is designed to strictly report:
1. **mAP@0.5**: The Mean Average Precision at an Intersection over Union (IoU) threshold of 0.5. This answers: "Did the bounding box overlap with the ground truth by at least 50%?".
2. **mAP@0.5:0.95**: A much stricter metric averaging precision across IoU thresholds from 0.5 to 0.95 in 0.05 increments. It signifies bounding box tightness and object identification accuracy.

A successful training pipeline logs steady improvement in these metrics, validating that the modified detection head has learned the distinct features of the new custom objects through transfer learning.
