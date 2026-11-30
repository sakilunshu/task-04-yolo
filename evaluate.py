import pandas as pd
import os

pred_csv = r"C:\Users\sakilunshu\Desktop\workspace\cjx.cv_camp\task-04-yolo\output\val_detections_conf025.csv"
gt_csv = r"C:\Users\sakilunshu\Desktop\workspace\cjx.cv_camp\task-04-yolo\output\val_ground_truth.csv"

df_pred = pd.read_csv(pred_csv)
df_gt = pd.read_csv(gt_csv)

def calculate_iou(box1,box2):
    x1_min,y1_min,x1_max,y1_max = box1
    x2_min,y2_min,x2_max,y2_max = box2

    inter_xmin = max(x1_min,x2_min)
    inter_ymin = max(y1_min,y2_min)
    inter_xmax = min(x1_max,x2_max)
    inter_ymax = min(y1_max,y2_max)

    if inter_xmax < inter_xmin or inter_ymax < inter_ymin:
        return 0.0

    inter_area = (inter_xmax - inter_xmin)*(inter_ymax - inter_ymin)

    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)

    union_area = box1_area + box2_area - inter_area

    if union_area == 0:
        return 0.0

    return inter_area / union_area

TP = 0
FP = 0
FN = 0
IOU_THRESHOLD = 0.5

unique_images = df_gt['image_name'].unique()

for img_name in unique_images:
    preds = df_pred[(df_pred['image_name'] == img_name) & (df_pred['x_min'].notna())]

    gts = df_gt[(df_gt['image_name'] == img_name) & (df_gt['x_min'].notna())]

    preds = preds.sort_values(by='confidence',ascending=False)

    gt_matched = [False]*len(gts)

    for _,pred_row in preds.iterrows():
        pred_box = [pred_row['x_min'],pred_row['y_min'],pred_row['x_max'],pred_row['y_max']]
        best_iou = 0
        best_gt_idx = -1

        for idx,(_,gt_row) in enumerate(gts.iterrows()):
            if gt_matched[idx] == True:
                continue

            gt_box = [gt_row['x_min'],gt_row['y_min'],gt_row['x_max'],gt_row['y_max']]
            iou = calculate_iou(pred_box,gt_box)

            if iou > best_iou :
                best_iou = iou
                best_gt_idx = idx

        if best_iou >= IOU_THRESHOLD:
            TP += 1
            gt_matched[best_gt_idx] = True
        else:
            FP += 1

    for matched in gt_matched:
        if not matched:
            FN += 1

if TP + FP > 0:
    precision = TP / (TP + FP)
else:
    precision = 0

if TP + FN > 0:
    recall = TP / (TP + FN)
else:
    recall = 0

print(f'======= 评估结果(conf=0.25,IOU=0.5) =======')
print(f'True Positives (TP - 正确检出): {TP}')
print(f'False Positives (FP - 误检):{FP}')
print(f'False Negatives (FN - 漏检):{FN}')
print(f'Precision (精确率) = {precision:.4f}')
print(f'Recall(召回率) = {recall:.4f}')