import streamlit as st
import cv2
import numpy as np
import torch
from model import UNet  # <-- keep your UNet in model.py
import os

# ---------------- Load Model ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)
model.load_state_dict(torch.load("brain_tumor_segmentation_model.model_dice_lose.40.new", map_location=device))
model.eval()

# ---------------- Utils ----------------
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


# ----------------------------
# Contour extraction
# ----------------------------
def extract_contours(image_np, mask):
    mask_uint8 = (mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = image_np.copy()
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)  # green contours
    return overlay

# ---------------- Streamlit UI ----------------
st.title("🧠 Brain Tumor Segmentation (U-Net)")

col1, col2 = st.columns(2)
uploaded_mask = None
with col1:
    uploaded_file = st.file_uploader("Upload Brain MRI Image", type=["jpg", "png", "jpeg"])
with col2:
    uploaded_mask = st.file_uploader("Optional: Upload Ground Truth Mask", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Read MRI
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    # Preprocess & predict
    input_tensor = preprocess_image(img)
    mask_pred = predict_mask(input_tensor)

    # Resize mask back to original size
    mask_resized = cv2.resize(mask_pred, (img.shape[1], img.shape[0]))

    # Overlay prediction
    overlay = img.copy()
    overlay[mask_resized > 0] = [255, 255, 0]  # Yellow overlay
    blended = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)

    # ---- Side by Side display ----
    st.subheader("🔍 Visual Comparison")
    if uploaded_mask is not None:
        mask_bytes = np.asarray(bytearray(uploaded_mask.read()), dtype=np.uint8)
        mask_true = cv2.imdecode(mask_bytes, cv2.IMREAD_GRAYSCALE)
        mask_true = cv2.resize(mask_true, (img.shape[1], img.shape[0]))
        mask_true = (mask_true > 127).astype(np.uint8) * 255

        colA, colB, colC, colD = st.columns(4)
        with colA: st.image(img, caption="Original", use_container_width=True)
        with colB: st.image(mask_resized, caption="Predicted Mask", use_container_width=True)
        with colC: st.image(mask_true, caption="Ground Truth Mask", use_container_width=True)
        with colD: st.image(blended, caption="Overlay", use_container_width=True)

        # Show metrics
        dsc = dice_score(mask_resized, mask_true)
        iou = iou_score(mask_resized, mask_true)
        st.success(f"📊 Dice Score: {dsc:.4f}")
        st.success(f"📊 IoU Score: {iou:.4f}")

    else:
        colA, colB, colC = st.columns(3)
        with colA: st.image(img, caption="Original", use_container_width=True)
        with colB: st.image(mask_resized, caption="Predicted Mask", use_container_width=True)
        with colC: st.image(blended, caption="Overlay", use_container_width=True)
