# 🧠 Brain Tumor Segmentation App

A **Streamlit web application** for **brain tumor segmentation** from MRI scans.  
The app allows uploading **PNG images only**, applies a trained deep learning model, and generates tumor segmentation masks with visualization overlays.

---

## 🚀 Features
- 📂 Upload **MRI scans (PNG only)**
- 🔍 Automatic tumor segmentation using a pretrained deep learning model
- 🎨 Overlay masks for clear visualization
- 💾 Download segmentation results (mask + overlay)
- 🌐 Interactive Streamlit UI

---

## 🛠️ Tech Stack
- **Frontend**: [Streamlit](https://streamlit.io/)
- **Backend**: Python, PyTorch / TensorFlow (depending on model)
- **Model**: Segmentation model (e.g., UNet, DeepLabV3)
- **Image Processing**: OpenCV, NumPy
- **Visualization**: Matplotlib

---

## 📦 Installation

### Clone the repository
```bash
git clone https://github.com/arsudheesh/MRBrainTest.git
cd MRBrainTest

###  Create virtual environment
```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

pip install -r requirements.txt

streamlit run streamlit_app.py