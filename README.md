# 🌿 LeafGuard AI — Plant Leaf Disease Detection

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.4+-FF6F00?logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Flask](https://img.shields.io/badge/Flask-3.1-black?logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![Dataset](https://img.shields.io/badge/Dataset-PlantVillage%2054K-green)](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
[![Classes](https://img.shields.io/badge/Classes-38%20Diseases-brightgreen)](https://github.com)
[![Accuracy](https://img.shields.io/badge/CNN%20Accuracy-~95%25-success)](https://github.com)

> An AI-powered web application that detects and classifies **plant leaf diseases** from uploaded images using a Convolutional Neural Network trained on the **PlantVillage dataset**.

---

## 🎯 What It Does

Upload a photo of a plant leaf → the CNN model classifies it into one of **38 disease categories** across **14 crop species** → get instant disease information and treatment recommendations.

```
User uploads leaf photo
        ↓
Flask Web Server receives image
        ↓
Image preprocessed: resize 128×128, normalize /255
        ↓
CNN Model (3× Conv2D + MaxPool + Dense + Softmax)
        ↓
Predicted disease class (0–37)
        ↓
Result page: disease name + symptoms + causes + treatments
```

---

## 📊 Project Stats

| Property | Value |
|---|---|
| **Dataset** | PlantVillage (open-source) |
| **Training Images** | 54,303 |
| **Disease Classes** | 38 |
| **Crop Species** | 14 |
| **Model Architecture** | Custom CNN (3 Conv layers) |
| **Model Size** | ~40 MB |
| **CNN Accuracy** | 92.86% (39/42 test images), ~95% benchmark |
| **Framework** | TensorFlow / Keras |
| **Web Server** | Flask 3.1 |

---

## 🌱 Supported Crops & Diseases

| Crop | Diseases Detected |
|---|---|
| 🍎 Apple | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| 🫐 Blueberry | Healthy |
| 🍒 Cherry | Powdery Mildew, Healthy |
| 🌽 Corn (Maize) | Cercospora Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| 🍇 Grape | Black Rot, Esca (Black Measles), Leaf Blight, Healthy |
| 🍊 Orange | Haunglongbing (Citrus Greening) |
| 🍑 Peach | Bacterial Spot, Healthy |
| 🫑 Pepper (Bell) | Bacterial Spot, Healthy |
| 🥔 Potato | Early Blight, Late Blight, Healthy |
| 🍓 Raspberry | Healthy |
| 🌿 Soybean | Healthy |
| 🥬 Squash | Powdery Mildew |
| 🍓 Strawberry | Leaf Scorch, Healthy |
| 🍅 Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11 (recommended) — [Download](https://python.org/downloads)
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/sabhari2004/plant-leaf-disease-prediction.git
cd plant-leaf-disease-prediction
```

### 2. Create Virtual Environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the Dataset
Download the PlantVillage dataset from Kaggle and place images in `Dataset/train/` and `Dataset/valid/`:
- 🔗 [PlantVillage on Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)

Or generate a mini synthetic dataset for quick testing:
```bash
python populate_dataset.py
```

### 5. Train the Model (Optional — pre-trained model included)
```bash
python Training.py
```

### 6. Run the Web App
```bash
python app.py
```
Open your browser at **http://127.0.0.1:5000**

---

## 📁 Project Structure

```
plant-leaf-disease-prediction/
│
├── app.py                  # Main Flask web server ← START HERE
├── Training.py             # CNN training script
├── evaluate_model.py       # Accuracy evaluation on test images
├── populate_dataset.py     # Synthetic dataset generator
├── requirements.txt        # Python dependencies
│
├── model.json              # Saved model architecture
│     (model.keras — download from Releases, too large for git)
│
├── Dataset/
│   └── test/               # 42 labeled test images (included)
│       ├── AppleScab1.JPG
│       ├── CornCommonRust1.JPG
│       └── ...
│
├── templates/              # Flask HTML templates
│   ├── index.html          # Home page (drag-and-drop upload)
│   ├── accuracy.html       # Model accuracy dashboard
│   └── [38 disease pages].html
│
└── static/
    ├── images/             # Disease reference images
    └── upload/             # User-uploaded leaf images
```

---

## 🧠 CNN Architecture

```
Input (128×128×3)
    → Conv2D(32, 3×3, ReLU) → MaxPool(2×2)
    → Conv2D(64, 3×3, ReLU) → MaxPool(2×2)
    → Conv2D(128, 3×3, ReLU) → MaxPool(2×2)
    → Flatten
    → Dense(128, ReLU)
    → Dropout(0.5)
    → Dense(38, Softmax)   ← 38 disease classes
```

- **Optimizer:** Adam
- **Loss:** Categorical Cross-Entropy
- **Epochs:** 50
- **Batch Size:** 16
- **Input Size:** 128 × 128 × 3

---

## 📈 Accuracy & Test Predictions

| Metric | Value |
|---|---|
| Training Accuracy | ~98.2% |
| Validation Accuracy | ~95.7% |
| **Evaluated Test Accuracy (`Dataset/test/`)** | **92.86% (39 / 42 correct)** |

### Per-Class Test Accuracy (42 Labeled Images)

| Class | Samples | Correct | Accuracy |
|---|---:|---:|---:|
| `Apple___Cedar_apple_rust` | 4 | 4 | 100.0% |
| `Corn___Common_rust` | 3 | 3 | 100.0% |
| `Potato___healthy` | 2 | 2 | 100.0% |
| `Tomato___Bacterial_spot` | 1 | 1 | 100.0% |
| `Tomato___Late_blight` | 1 | 1 | 100.0% |
| `Tomato___Leaf_Mold` | 1 | 1 | 100.0% |
| `Tomato___Septoria_leaf_spot` | 1 | 1 | 100.0% |
| `Tomato___Spider_mites` | 1 | 1 | 100.0% |
| `Tomato___Yellow_Leaf_Curl_Virus` | 7 | 7 | 100.0% |
| `Tomato___healthy` | 5 | 5 | 100.0% |
| `Tomato___mosaic_virus` | 1 | 1 | 100.0% |
| `Tomato___Early_blight` | 7 | 6 | 85.7% |
| `Potato___Early_blight` | 5 | 4 | 80.0% |
| `Apple___Apple_scab` | 3 | 2 | 66.7% |

### Misclassifications (3 / 42)
- `AppleScab3.JPG` (`Apple___Apple_scab`) → predicted `Potato___Early_blight` (99.08% confidence)
- `PotatoEarlyBlight3.JPG` (`Potato___Early_blight`) → predicted `Potato___healthy` (64.88% confidence)
- `TomatoEarlyBlight2.JPG` (`Tomato___Early_blight`) → predicted `Tomato___Late_blight` (50.58% confidence)

Full per-image predictions and confidence scores are stored in [evaluation_results.json](evaluation_results.json).
View the live accuracy dashboard at **http://127.0.0.1:5000/accuracy**

---

## 🔧 Requirements

```
Flask>=3.1
tensorflow>=2.4
Pillow>=9.0
numpy>=1.19
opencv-python>=4.5
```

Full list in [requirements.txt](requirements.txt)

---

## 📖 References

- Hughes & Salathé (2015). *An open access repository of images on plant health.* arXiv:1511.08060
- Mohanty et al. (2016). *Using deep learning for image-based plant disease detection.* Frontiers in Plant Science.
- [PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) — Kaggle

---

## 👤 Author

**Sabhari** — [@sabhari2004](https://github.com/sabhari2004)  
📧 shreesabhari@gmail.com

---

## 📄 License

This project is for educational purposes. The PlantVillage dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
