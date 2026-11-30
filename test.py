from ultralytics import YOLO
model = YOLO("yolov8n.pt")
print(model.names)
results = model.predict(
    source="data/val/images",
    conf = 0.25,
    iou = 0.7,
    imgsz = 640,
    device = "cpu",
    save = True,
    project = "output",
    name = "val-cond025"
)