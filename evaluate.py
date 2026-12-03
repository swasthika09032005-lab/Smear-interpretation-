from pathlib import Path
from ultralytics import YOLO
w=Path("runs/hematology_detector/weights/best.pt")
if not w.exists(): raise FileNotFoundError("Train first; expected best.pt in runs/hematology_detector/weights/")
m=YOLO(str(w)); metrics=m.val(data="dataset/data.yaml",split="test",imgsz=640)
print(metrics)
print("Review per-class precision, recall, confusion matrix and false positives/negatives. Metrics do not establish clinical validity.")
