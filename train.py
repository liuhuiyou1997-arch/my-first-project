from datetime import datetime
import os
import wandb
import torch
import math
from ultralytics import YOLO, settings

import ultralytics.utils.loss
import ultralytics.utils.metrics

def w_bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, SIoU=False, eps=1e-7):
    if xywh:  # transform from xywh to xyxy
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
        b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
        b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
    else:  # x1, y1, x2, y2 = box1
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    # Intersection area
    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)

    # Union Area
    union = w1 * h1 + w2 * h2 - inter + eps

    # IoU
    iou = inter / union
    
    cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
    ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
    
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4

    return iou * torch.exp((rho2 / c2))

print("正在替换系统 IoU 函数为 WIoU...")
ultralytics.utils.metrics.bbox_iou = w_bbox_iou
ultralytics.utils.loss.bbox_iou = w_bbox_iou
print("替换完成！本次训练将强制使用 WIoU。")


def train(model, config, weight_path=None):
    # load pretrained weight
    if weight_path is not None:
        model.load(weight_path)
    
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_WIoU"
    
    # wandb init
    wandb.init(
        project=config["project"],
        name=run_name,
        tags=config["tags"],
        config={
            "model_type": config["model"],
            "pretrain_weight": config["pretrained_weight"],
            "dataset": config["data_path"],
            "loss_type": "WIoU_v1", 
        },
    )
    # train
    results = model.train(
        name=run_name,
        data=config["data_path"],
        epochs=config["num_epochs"],
        batch=config["batch_size"],
        imgsz=config["image_size"],
        device=config["device"],
        workers=config["workers"],
        patience=config["patience"],
        
        # 这里调整 Box Gain (box 损失权重) 
        box=7.5,    # 默认是7.5。如果你觉得 WIoU 效果波动大，可以尝试改为 5.0 或 10.0
    )
    
   
    print("\n" + "="*50)
    print("Final Training Metrics:")
    print("="*50)
    if hasattr(results, 'results_dict'):
        for key, value in results.results_dict.items():
            print(f"{key}: {value:.4f}")
    print("="*50 + "\n")
    return results




def test(run_name, config):
    wandb.init(project=config["project"], name=f"${run_name}_test", tags="test")
    model_path = os.path.join(
        settings["runs_dir"], "detect", run_name, "weights", "best.pt"
    )
    model = YOLO(model_path)
    results = model.val(
        data=config["data_path"],
        batch=config["batch_size"],
        imgsz=config["image_size"],
        device=config["device"],
    )
    print("\n" + "="*50)
    print("Test Metrics:")
    print("="*50)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print("="*50 + "\n")
