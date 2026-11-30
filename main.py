from ultralytics import YOLO
import pandas as pd
import os

model = YOLO("yolov8n.pt")

print("正在预测图片...")
results = model.predict(
    source='data/val/images',
    conf = 0.50,
    iou = 0.7,
    imgsz = 640,
    device = 'cpu',
    save = True,
    project = 'output',
    name="val-conf050",
    verbose = False
)

detection_records = []
target_class_id = 42

for r in results:
    img_name = os.path.basename(r.path)
    boxes = r.boxes

    current_image_forks = []

    if len(boxes) > 0:
        for box in boxes:
            cls_id = int(box.cls[0].item())

            if cls_id == target_class_id:
                conf = float(box.conf[0].item())
                x_min,y_min,x_max,y_max = box.xyxy[0].tolist()

                current_image_forks.append({
                    'image_name':img_name,
                    'class_id':cls_id,
                    'class_name':model.names[cls_id],
                    'confidence':round(conf,4),
                    'x_min':round(x_min,2),
                    'y_min':round(y_min,2),
                    'x_max':round(x_max,2),
                    'y_max':round(y_max,2)
                })

    if len(current_image_forks) > 0:
        detection_records.extend(current_image_forks)
    else:
        detection_records.append({
            'image_name':img_name,
                'class_id':None,
                'class_name':None,
                'confidence':None,
                'x_min':None,
                'y_min':None,
                'x_max':None,
                'y_max':None
        })

df = pd.DataFrame(detection_records)
os.makedirs("output",exist_ok=True)
csv_path = "output/val_detections_conf050.csv"
df.to_csv(csv_path,index=False,encoding="utf-8-sig")

print(f'处理完成！结果已保存至：{csv_path}')
print(df.head(10))