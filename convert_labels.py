import os
import pandas as pd

labels_dir = "data/val/labels"

images_dir = "data/val/images"

target_class_id = 42

gt_records = []

images_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg','.png','.jpe'))]

for img_name in images_files:
    base_name = os.path.splitext(img_name)[0]
    txt_path = os.path.join(labels_dir,base_name + '.txt')

    if not os.path.exists(txt_path):
        gt_records.append({
            "image_name":img_name,"class_id":None,
            "x_min":None,"y_min":None,"x_max":None,"y_max":None
        })
        continue

    from PIL import Image
    with Image.open(os.path.join(images_dir,img_name)) as img:
        img_w,img_h = img.size

    has_fork = False
    with open(txt_path,'r') as f:
        lines = f.readlines()
        
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:continue

        c_id,x_c,y_c,w,h = map(float,parts)

        x_c *= img_w
        y_c *= img_h
        w *= img_w
        h *= img_h

        x_min = x_c - w / 2
        y_min = y_c - h / 2
        x_max = x_c + w / 2
        y_max = y_c + h / 2

        has_fork = True
        gt_records.append({
            "image_name":img_name,
            "class_id": target_class_id,
            "x_min": round(x_min,2),
            "y_min": round(y_min,2),
            "x_max": round(x_max,2),
            "y_max": round(y_max,2)
        })

    if not has_fork:
        gt_records.append({
            "image_name": img_name,"class_id":None,
            "x_min": None,"y_min":None,"x_max":None,"y_max":None
        })

df_gt = pd.DataFrame(gt_records)
os.makedirs("output",exist_ok=True)
gt_csv_path = "output/val_ground_truth.csv"
df_gt.to_csv(gt_csv_path,index=False,encoding="utf-8-sig")

print(f'标注转换完成！已保存至：{gt_csv_path}')
print(df_gt.head(10))