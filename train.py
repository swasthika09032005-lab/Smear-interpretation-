from pathlib import Path
from ultralytics import YOLO
data=Path("dataset/data.yaml")
if not data.exists(): raise FileNotFoundError("Create dataset/data.yaml and add expert-labelled YOLO-format images first.")
# General pretrained weights are only an initialization; they are NOT hematology-trained.
model=YOLO("yolov8n.pt")
model.train(data=str(data),epochs=60,imgsz=640,batch=8,project="runs",name="hematology_detector",patience=15)
print("Review validation errors and metrics before using the weights.")
