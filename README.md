# 🦴 Bone AI Sol: Bone Fracture Detection Platform

> A clinical-grade, multi-task deep learning platform combining **EfficientNet-B2** and a **Custom Edge CNN** to identify bone fractures and classify skeletal regions. Features a high-performance cross-platform **React/Capacitor/Android application** running fully offline, on-device ONNX inference, and a highly modular **Flask REST API**.

---

## 🌟 Platform Highlights
- 🧠 **Hybrid CNN Architecture**: Fuses **EfficientNet-B2** features with a custom-engineered **Edge CNN** specifically designed to detect fine structural boundary disruptions in X-Rays.
- 📱 **Fully Offline Mobile Client**: Run predictions 100% offline directly in your browser or as a native Android App via Ionic Capacitor. No patient data ever leaves the device.
- 🔍 **Interactive Attention Heatmaps**: Includes interactive, model-based visual explanations:
  - **Client-Side Occlusion Sensitivity Mapping**: Dynamically occludes scan regions in real-time in the browser to isolate fracture focal points.
  - **Server-Side Grad-CAM**: Outputs true gradient-weighted class activation mapping on the final deep convolutional heads.
- 📈 **State-of-the-Art Evaluation**: Includes detailed training loss curves, ROC/PR curves, confusion matrices, calibration plots, and study-level CSV metrics.

---

## 🏗️ Technical Architecture

### 1. Hybrid Model Fusion
Fine hairline fractures are often missed by standard convolutional networks as downsampling layers discard high-frequency boundary details. To combat this, **Bone AI Sol** implements a dual-stream fusion architecture:
- **Stream A (EfficientNet-B2 Backbone)**: Extracts rich semantic descriptors and global context.
- **Stream B (Custom Edge CNN)**: Implements localized edge-detection filters and shallow conv blocks to specifically highlight high-frequency bone contours.
- **Fusion Layer**: Concatenates features from both streams into a unified dense bottleneck (512-D), followed by multi-task output heads.

```mermaid
graph TD
    Input[Input X-Ray Image: 224x224x3] --> StreamA[Stream A: EfficientNet-B2]
    Input --> StreamB[Stream B: Custom Edge CNN]
    
    StreamA -->|1408 features| Cat[Feature Concatenation: 1472-D]
    StreamB -->|64 features| Cat
    
    Cat --> Dense[Dense Layer: 512-D]
    Dense --> HeadA[Fracture Head: 1 logit]
    Dense --> HeadB[Body Part Head: 7 logits]
    
    HeadA -->|Sigmoid Calibration| BinaryOutput[Normal / Fractured]
    HeadB -->|Softmax Class Selection| MultiOutput[7 Skeletal Joints]
```

### 2. Multi-Task Learning Targets
1. **Fracture Classification (Binary)**: Calibrated output mapping to `Fracture Detected` vs `Normal`.
2. **Skeletal Part Labeling (7 Classes)**: Automatically identifies the targeted anatomical site:
   - `XR_ELBOW`, `XR_FINGER`, `XR_FOREARM`, `XR_HAND`, `XR_HUMERUS`, `XR_SHOULDER`, `XR_WRIST`

---

## 📂 Repository Structure

The workspace is organized into clean, self-contained, and industry-standard modules:

```
CUSTOM CNN/
├── model_training/          # Deep learning research, notebooks, and evaluations
│   ├── EfficientNet_B2_+_Edge_CNN_Fusion.ipynb  # Primary training notebook
│   ├── efficientnet_b2_+_edge_cnn_fusion.py    # Training python script
│   ├── convert_to_onnx.py                      # Exports PyTorch weights to ONNX
│   ├── fast_multitask_history.csv              # Multi-task epoch history log
│   ├── ieee_overall_metrics.csv                # Overall metrics validation summary
│   ├── ieee_per_body_part_metrics.csv          # Per-skeletal-joint metrics
│   ├── ieee_study_level_metrics.csv            # MURA study-level classification accuracy
│   └── ieee_*.png                              # ROC, PR, confusion, calibration, & loss plots
│
├── backend/                 # Flask REST API Web Server
│   ├── app.py               # Main Flask app, uploads pipeline, and DB management
│   ├── model_utils.py       # Inference engine & server-side Grad-CAM logic
│   ├── models.py            # SQLite database schema models
│   ├── requirements.txt     # Python dependencies
│   ├── best_model.pth       # Trained PyTorch model checkpoint (34MB)
│   └── uploads/             # Patient scan repository & Grad-CAM outputs (ignored)
│
├── frontend/                # React Native Web & Mobile Client Application
│   ├── src/                 # App source code (Components, CSS, ONNX loader)
│   │   ├── App.jsx          # Offline browser ONNX runtime & state orchestration
│   │   ├── index.css        # Premium glassmorphic styling sheet
│   │   └── main.jsx         # App mounting entry point
│   ├── public/              # Public asset folder
│   │   └── models/
│   │       └── model.onnx   # Exported production ONNX weights (33MB)
│   ├── android/             # Native Android Studio Project via Capacitor
│   ├── package.json         # JavaScript dependencies
│   ├── capacitor.config.json# Ionic Capacitor native device configuration
│   ├── apply_icon.py        # Automates generation of Android app launcher icons
│   └── icon_source.png      # App launcher logo source
│
└── .gitignore               # Multi-environment workspace configuration gitignore
```

---

## 💻 Setup & Installation

### 1. Model Training & Conversion (`model_training/`)
To retrain or adjust hyperparameters, use the research tools inside `model_training/`:
```bash
# Navigate to training folder
cd model_training

# Run the training script
python efficientnet_b2_+_edge_cnn_fusion.py

# Export PyTorch weights (.pth) to ONNX format (.onnx) for the frontend client
python convert_to_onnx.py
```

---

### 2. Frontend Client (`frontend/`)
The frontend client uses a premium glassmorphic dark palette with custom HSL variables and Outfit typography. It runs fully client-side using WebAssembly-based **ONNX Runtime Web**.

#### Web Browser Execution:
1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
2. Install npm dependencies:
   ```bash
   npm install
   ```
3. Boot Vite development server locally:
   ```bash
   npm run dev
   ```
4. Access the web interface on `http://localhost:5173`.

#### Native Android Build (Capacitor):
1. Compile production JS bundles:
   ```bash
   npm run build
   ```
2. Sync compiled bundles with the Android Gradle project:
   ```bash
   npx cap sync
   ```
3. Open the Android project in Android Studio to test on physical devices or emulators:
   ```bash
   npx cap open android
   ```
4. _(Optional)_ Regenerate app launcher icons using the custom utility:
   ```bash
   python apply_icon.py
   ```

---

### 3. Backend REST Server (`backend/`)
The Python server is fully self-contained, packing its own `best_model.pth` and running local SQLAlchemy data schemas.

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```
2. Create and active a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On MacOS/Linux:
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Spin up the Flask API locally:
   ```bash
   python app.py
   ```
5. The REST API runs on `http://localhost:5000`. You can perform automated evaluations using POST requests to `/api/predict` (attaching an image under the `image` parameter).

---

## 📊 Evaluation & Metrics

The platform achieves outstanding diagnostic performance, logged under the `model_training/` folder:

- **Overall Calibration**: Excellent reliability curve mapping confidence intervals perfectly to actual positive probabilities (`ieee_calibration_curve.png`).
- **Bone Classification Specificity**: High ROC performance for individual joints (`ieee_roc_curve.png`), particularly for Humeral and Shoulder fractures where custom boundary-edge features show significant accuracy gains.
- **Training Convergence**: Robust dual-task learning curve stabilization (`ieee_training_loss.png`) without signs of overfitting, demonstrating the effectiveness of homoscedastic uncertainty multi-task weights.

---

## 🛡️ License & Attributions
This codebase is developed for medical diagnostic research. Predictions must be cross-verified by a certified radiologist before diagnostic use.
- Core Training Framework: PyTorch
- Edge Backbone: timm (EfficientNet-B2)
- Client runtime: ONNX Runtime Web (WASM execution provider)
- Mobile Wrapper: Ionic Capacitor
