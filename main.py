#  This script handles the trainin of a YOLO OBB< Oriented Bounding Boxes > on our custom dataset
 
from ultralytics import YOLO
import torch
import os


# First, we check to be sure have valid labels


def check_obb_labels(label_dir):
    print(f"🔍 Checking labels in {label_dir}...")
    for filename in os.listdir(label_dir):
        if not filename.endswith('.txt'):
            continue
        with open(os.path.join(label_dir, filename)) as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split()
                if len(parts) != 9:
                    raise ValueError(f"❌ Invalid label: {filename}, line {line_num}")
    print("✅ Labels OK")



# Please use a gpu, if you have one,however, the model best.pt was trained on a cpu


device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🚀 Using device: {device}")

model = YOLO('yolov8n-obb.pt')

results = model.train(
    data='data.yaml',
    epochs=100,                  
    imgsz=640,                  # ← you could reduce this on even lower performance devices
    batch=6,                    
    device=device,
    workers=2,                  
    cache=False,                # ⚠️ you could set this to true for better performance
    # Disable heavy augmentations:
    augment=True,
    mosaic=0.0,                 
    mixup=0.0,                  
    copy_paste=0.0,
    degrees=15.0,               # Mild rotation
    translate=0.1,
    scale=0.3,
    fliplr=0.5,
    # Precision (GPU only, but helps overall pipeline):
    half=True if device == 'cuda' else False,  # FP16 if GPU
    #
    name='runs/yolov8n_obb',
    patience=15, # training will end if acuracy does not improve after 15 epochs from n, with n being the best performing epoch, maybe inrease this? if you have the compute
    exist_ok=True,
)

# Export to onnx, really helpful if you want to run without pytorch and its 2gb + of dependecies


model.export(
    format='onnx',
    imgsz=640,                  # Match training size
    dynamic=True,
    opset=12,
    simplify=True
)
print("ONNX exported !")
