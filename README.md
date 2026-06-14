# 🎯 VisionScan AI — Real-Time Object Detection System

> **Developed by:** Shreya Mishra
> **Project Type:** College Project — CNN / Computer Vision
> **Version:** 1.0.0

---

## 📌 Project Overview

**VisionScan AI** is an intelligent real-time object detection system built using a **Convolutional Neural Network (CNN)** pipeline with **Transfer Learning** on MobileNetV2. The system is capable of detecting and localizing 80+ object categories from images and live webcam feeds, wrapped in a clean and interactive **Streamlit** web interface.

This project demonstrates end-to-end deep learning pipeline implementation — from data preprocessing and feature extraction to bounding box prediction and visual output.

---

## ✨ Features

### 🔴 Core Features
| Feature | Description |
|---|---|
| 📸 Image Upload Detection | Upload any image and detect objects instantly |
| 🎥 Live Webcam Detection | Real-time object detection via webcam feed |
| 📦 Bounding Boxes | Colored bounding boxes with class labels and confidence scores |
| 📊 Detection Summary | Object count, category breakdown after each detection |

### 🟡 Advanced Features
| Feature | Description |
|---|---|
| 🎯 Confidence Threshold Slider | Adjust detection sensitivity (0% – 100%) |
| 📈 Detection Bar Chart | Visual frequency chart of all detected objects |
| 🖼️ Before / After Comparison | Side-by-side view of original vs. annotated image |
| 📥 Download Result | Save the annotated image with bounding boxes |
| 🕐 Detection History | Tracks and displays last 5 detection sessions |

### 🟢 Bonus Features
| Feature | Description |
|---|---|
| 📹 Video File Upload | Upload a video and run frame-by-frame detection |
| 📋 Export Report | Export detection results as CSV |
| 🌙 Dark / Light Mode | Toggle UI theme for comfort |

---

## 🔄 CNN Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     CNN PIPELINE FLOW                       │
└─────────────────────────────────────────────────────────────┘

  [Input Image / Webcam Frame]
            │
            ▼
  ┌─────────────────────┐
  │   Preprocessing     │  ← Resize (224x224), Normalize [0,1],
  │                     │    BGR→RGB, Batch Dimension Add
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  CNN Backbone       │  ← MobileNetV2 (pretrained on ImageNet)
  │  (Feature Extract)  │    Frozen Convolutional Layers
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  Detection Head     │  ← SSD / Custom Dense Layers
  │                     │    Class Scores + Bounding Box Coords
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  Post-Processing    │  ← Non-Max Suppression (NMS)
  │                     │    Confidence Thresholding
  └─────────────────────┘
            │
            ▼
  ┌─────────────────────┐
  │  Output             │  ← Annotated Image, Labels,
  │                     │    Confidence Scores, Stats
  └─────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.10+ |
| **Deep Learning** | TensorFlow 2.x / Keras |
| **CNN Backbone** | MobileNetV2 (Transfer Learning) |
| **Computer Vision** | OpenCV |
| **Frontend / UI** | Streamlit |
| **Data Handling** | NumPy, Pandas |
| **Visualization** | Matplotlib, Plotly |
| **Dataset** | COCO (80 object classes, pretrained weights) |

---

## 📁 Project Structure

```
VisionScan-AI/
│
├── app.py                   ← Streamlit main application
│
├── model/
│   ├── train.py             ← Model training script
│   ├── detect.py            ← Core detection logic
│   ├── pipeline.py          ← Full CNN pipeline
│   └── model.h5             ← Saved trained model weights
│
├── utils/
│   ├── preprocess.py        ← Image preprocessing utilities
│   ├── visualize.py         ← Bounding box drawing & charts
│   ├── nms.py               ← Non-Max Suppression logic
│   └── export.py            ← CSV/image export utilities
│
├── dataset/
│   ├── coco_labels.txt      ← 80 COCO class labels
│   └── sample_images/       ← Test images for demo
│
├── history/                 ← Detection history storage (JSON)
│
├── requirements.txt         ← All Python dependencies
├── README.md                ← Project documentation
└── .gitignore
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.10 or higher
- pip package manager
- Webcam (for live detection feature)

### Step 1 — Clone the Repository
```bash
git clone https://github.com/shreya-mishra/visionscan-ai.git
cd VisionScan-AI
```

### Step 2 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Run the Application
```bash
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`

---

## 📦 Requirements

```
tensorflow>=2.10.0
keras>=2.10.0
opencv-python>=4.7.0
streamlit>=1.28.0
numpy>=1.23.0
pandas>=1.5.0
matplotlib>=3.6.0
plotly>=5.13.0
Pillow>=9.4.0
```

---

## 📊 Model Details

| Parameter | Value |
|---|---|
| **Base Model** | MobileNetV2 |
| **Input Size** | 224 × 224 × 3 |
| **Pretrained On** | ImageNet (1.2M images) |
| **Fine-tuned On** | COCO Dataset |
| **Object Classes** | 80 |
| **Training Strategy** | Transfer Learning + Fine-tuning |
| **Optimizer** | Adam (lr = 0.001) |
| **Loss Function** | Categorical Crossentropy + Smooth L1 |

---

## 🎓 Learning Outcomes

- Understanding of CNN architecture and feature extraction
- Hands-on experience with Transfer Learning using MobileNetV2
- Implementation of object detection pipeline (end-to-end)
- Practical use of Non-Max Suppression (NMS) for bounding box refinement
- Building ML-powered interactive web applications using Streamlit

---

## 👩‍💻 Author

**Shreya Mishra**
B.Tech — Information technology
CNN | Computer Vision | Python

---

## 📄 License

This project is developed for academic purposes.
© 2024 Shreya Mishra. All rights reserved.
