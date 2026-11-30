from ultralytics import YOLO

model = YOLO("runs/detect/train-5/weights/best.pt")

results = model.predict(
    source=r'C:\Users\sakilunshu\Desktop\workspace\cjx.cv_camp\task-04-yolo\dataset\images\val\val5.png',
    save=True,
    conf=0.01,
    project = 'output',
    name="finetunw_test"
)