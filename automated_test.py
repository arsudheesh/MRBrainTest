import torch
from torchvision import transforms
from PIL import Image
from pathlib import Path
import pandas as pd
import argparse
from model import UNet 
import cv2
import numpy as np
import torch
from model import UNet  # <-- keep your UNet in model.py
import os
# -------------------------------
# 1. Argument parser
# -------------------------------
parser = argparse.ArgumentParser(description="Predict tumor masks and generate report")
parser.add_argument("--test_folder", type=str, required=True, help="Path to folder containing test images")
parser.add_argument("--mask_folder", type=str, required=True, help="Path to folder containing ground truth masks")
parser.add_argument("--output_folder", type=str, default="predicted_masks", help="Folder to save predicted masks")
parser.add_argument("--model_path", type=str, default="best_model_clean.pth", help="Path to trained UNet model")
args = parser.parse_args()

test_folder = Path(args.test_folder)
mask_folder = Path(args.mask_folder)
output_folder = Path(args.output_folder)
output_folder.mkdir(exist_ok=True)

# -------------------------------
# 2. Load UNet model
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


model = UNet()
model.to(device)
state_dict = torch.load(args.model_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

# -------------------------------
# 3. Preprocessing
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((256, 256)),  # adjust to your model
    transforms.ToTensor(),
])

# -------------------------------
# 4. Metrics
# -------------------------------
def dice_score(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)
    intersection = np.logical_and(pred, target).sum()
    return (2. * intersection) / (pred.sum() + target.sum() + 1e-8)

def iou_score(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)
    intersection = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    return intersection / (union + 1e-8)

def preprocess_image(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return torch.tensor(img).unsqueeze(0).to(device)

def predict_mask(image):
    with torch.no_grad():
        pred = model(image)
        pred = (pred.squeeze().cpu().numpy() > 0.5).astype(np.uint8) * 255
    return pred
# -------------------------------
# 5. Loop through test images
# -------------------------------
report = []
count = 0
for img_path in test_folder.glob("*.*"):
    count += 1
    if count > 100:
        break
    if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    with open(img_path, "rb") as f:
        byte_array = f.read()
    # Read MRI
    file_bytes = np.asarray(bytearray(byte_array), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)


    # Preprocess & predict
    input_tensor = preprocess_image(img)
    mask_pred = predict_mask(input_tensor)

    # Resize mask back to original size
    mask_resized = cv2.resize(mask_pred, (img.shape[1], img.shape[0]))
    mask_save_path = output_folder/(img_path.stem + "_prediction.png")
    cv2.imwrite(mask_save_path, mask_resized)
    gt_path = mask_folder / (img_path.stem + ".png")
    if not gt_path.exists():
        print(f"Ground truth mask not found for {img_path.name}")
        continue
    with open(gt_path, "rb") as f:
        mask_bytes = f.read()
    mask_bytes = np.asarray(bytearray(mask_bytes), dtype=np.uint8)
    mask_true = cv2.imdecode(mask_bytes, cv2.IMREAD_GRAYSCALE)
    mask_true = cv2.resize(mask_true, (img.shape[1], img.shape[0]))
    mask_true = (mask_true > 127).astype(np.uint8) * 255



    

    # Compute metrics
    dsc = dice_score(mask_resized, mask_true)
    iou = iou_score(mask_resized, mask_true)
    print(f"📊 Dice Score: {dsc:.4f}")
    print(f"📊 IoU Score: {iou:.4f}")


    report.append({
        "Image": img_path.name,
        "Prediction": str(mask_save_path),
        "GroundTruth": str(gt_path),
        "Dice": dsc,
        "IoU": iou
    })

# -------------------------------
# 6. Save report
# -------------------------------
report_df = pd.DataFrame(report)
report_df.to_csv("segmentation_report.csv", index=False)
print("Report saved as segmentation_report.csv")

import matplotlib.pyplot as plt
# After running prediction and generating report_df
# report_df should have columns: ["Image", "Prediction", "GroundTruth", "Dice", "IoU"]

# -------------------------------
# 1. Plot Dice score distribution
# -------------------------------
plt.figure(figsize=(10,5))
plt.hist(report_df["Dice"], bins=20, color='skyblue', edgecolor='black')
plt.title("Distribution of Dice Scores")
plt.xlabel("Dice Score")
plt.ylabel("Number of Images")
plt.grid(True)
plt.savefig("dice_score_distribution.png")
plt.show()

# -------------------------------
# 2. Percentage of images below 85%
# -------------------------------
threshold = 0.85
below_threshold = (report_df["Dice"] < threshold).sum()
total_images = len(report_df)
percent_below = (below_threshold / total_images) * 100

print(f"Images with Dice score below {threshold*100:.0f}%: {below_threshold} / {total_images} ({percent_below:.2f}%)")

# Optional: Plot pie chart
plt.figure(figsize=(6,6))
plt.pie([below_threshold, total_images-below_threshold],
        labels=[f"<85% Dice", f">=85% Dice"],
        autopct='%1.1f%%',
        colors=['red','green'])
plt.title("Percentage of Images Below 85% Dice")
plt.savefig("dice_score_pie.png")
plt.show()