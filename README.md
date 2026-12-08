# Solar-Panel-Defect-Detection

🔹 **Detecting and segmenting solar panel defects with YOLOv9c-seg, compared against YOLOv8l-seg, with a Streamlit inspection app**

**Highlights**
- 6 defect classes on a custom Roboflow-annotated dataset of 721 images (501 train / 146 validation / 74 test)
- YOLOv9c-seg: **0.780 box / 0.749 mask mAP@50** on the held-out test split (74 images)
- Compared with YOLOv8l-seg under identical training settings: comparable accuracy, with about 40% fewer parameters for YOLOv9c-seg (27.6M vs 45.9M)
- Streamlit app for image upload, annotated detections and class-wise defect counts

---

## 📘 Overview
This project detects and segments surface defects in solar panels using the **YOLOv9c-seg** model.
The goal is to support the inspection process by identifying defective panels automatically, reducing manual effort and maintenance downtime.

---

## 🧠 Objectives
- Train a defect detection and segmentation model for solar panels using YOLOv9c-seg.
- Segment defective regions to support maintenance planning.
- Evaluate performance across multiple defect classes and compare against YOLOv8l-seg.
- Provide an interactive application for visualizing detection results.

---

## 🗂️ Dataset
- **Source:** Custom dataset prepared using [Roboflow](https://roboflow.com/) (dataset page licensed CC BY 4.0).
- **Total images:** 721 labeled images: 501 train, 146 validation, 74 test (817 instances in the test split).
- **Classes:** 6 defect categories: *Bird-drop, Defective, Dusty, Electrical-Damage, Non-Defective, Physical-Damage*.
- **Structure:**
```text
train/
  images/
  labels/
val/
  images/
  labels/
test/
  images/
  labels/
```

---

## ⚙️ Tools & Technologies
| Category | Tools / Libraries |
|-----------|-------------------|
| Programming | Python |
| ML framework | Ultralytics YOLO (YOLOv9c-seg, YOLOv8l-seg), PyTorch |
| Data handling | Pandas, NumPy |
| Visualization | OpenCV, Matplotlib |
| Deployment | Streamlit |
| Version control | Git, GitHub |

---

## 🚀 Implementation Steps
1. **Data preparation:** dataset annotated and exported from Roboflow (auto-orient, resize to 640×640). Augmentation was applied during training by Ultralytics' built-in pipeline (mosaic, flips, HSV, scale/translate).
2. **Model training:** trained YOLOv9c-seg and YOLOv8l-seg for segmentation in Google Colab, with early stopping.
3. **Evaluation:** measured precision, recall, mAP@50 and mAP@50-95 (box and mask) on the test split, overall and per class.
4. **Deployment:** built a Streamlit web app that runs the trained model on uploaded images and shows the detected and segmented defects.

---

## 📂 Project Structure
```text
Solar-Panel-Defect-Detection/
│
├── app/
│   ├── app.py                       # Streamlit web application
│
├── train/
│   ├── Train_Solaryolov9.ipynb      # YOLOv9c-seg training notebook (Google Colab)
│   ├── Train_Solar_YOLOv8l.ipynb    # YOLOv8l-seg training notebook (Google Colab)
│
├── assets/
│   ├── app_screenshot.png           # App screenshot used in this README
│
├── yolov9_best.pt                   # Trained YOLOv9c-seg model weights
├── requirements.txt                 # Dependencies for the app and notebooks
└── README.md                        # Project documentation (this file)
```

---

## 💾 Clone the Repository
```bash
git clone https://github.com/arshiakauser/Solar-Panel-Defect-Detection.git
cd Solar-Panel-Defect-Detection
```

---

## ⚙️ Environment Setup (Streamlit app)

The training notebooks run in Google Colab (see below). To run the app on your own computer:

**1. Create and activate an environment**
```bash
# Create a virtual environment
python -m venv solar_env

# Activate it
# Windows:
solar_env\Scripts\activate
# macOS/Linux:
source solar_env/bin/activate
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```
`requirements.txt`:
```
ultralytics>=8.3.220
streamlit
opencv-python
pillow
numpy
pandas
matplotlib
roboflow
```
`roboflow` and `matplotlib` are used by the training notebooks; the app uses the rest.

---

## 🚀 Model Training

Both models were trained in Google Colab (Tesla T4 GPU).

[![Open YOLOv9c in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arshiakauser/Solar-Panel-Defect-Detection/blob/main/train/Train_Solaryolov9.ipynb) YOLOv9c-seg notebook

[![Open YOLOv8l in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arshiakauser/Solar-Panel-Defect-Detection/blob/main/train/Train_Solar_YOLOv8l.ipynb) YOLOv8l-seg notebook

| Setting | YOLOv9c-seg | YOLOv8l-seg |
|---|---|---|
| Epochs (maximum) | 50 | 50 |
| Early stopping patience | 10 | 10 |
| Image size | 640 | 640 |
| Batch size | 16 (default) | 16 |

Evaluation outputs were produced with Ultralytics 8.3.220 (YOLOv9c-seg) and 8.4.230 (YOLOv8l-seg).

**To run the notebooks (Google Colab):**
1. Click one of the "Open in Colab" badges above (or upload the notebook from the `train/` folder to Colab) and select a GPU runtime (T4).
2. Add your Roboflow API key in Colab: key icon in the left sidebar, then **Add new secret**, name `ROBOFLOW_API_KEY`, and turn on notebook access. The key is never stored in the notebook.
3. Run the cells in order. The notebooks download the dataset from Roboflow, train, and evaluate on the test split.
4. Download the best weights (`runs/segment/.../weights/best.pt`) and save them as `yolov9_best.pt` in the project root.

The notebooks read the API key with `google.colab.userdata`, so they are written for Colab. Running them on a local machine needs that line changed to read the key from an environment variable.

**Dataset structure** (as exported by Roboflow, used by the notebooks):
```text
dataset/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── data.yaml
```

---

## 📊 Model Performance

Evaluated on the held-out **test split** (74 images, 817 instances). B = bounding box, M = segmentation mask.

| Metric | YOLOv9c-seg (B) | YOLOv9c-seg (M) | YOLOv8l-seg (B) | YOLOv8l-seg (M) |
|---|---|---|---|---|
| Precision | 0.773 | 0.759 | 0.801 | 0.806 |
| Recall | 0.747 | 0.735 | 0.706 | 0.679 |
| mAP@50 | 0.780 | 0.749 | 0.770 | 0.740 |
| mAP@50-95 | 0.587 | 0.509 | 0.585 | 0.512 |

| Model | Parameters |
|---|---|
| YOLOv9c-seg | 27.6M |
| YOLOv8l-seg | 45.9M |

The two models performed comparably (differences are about 1–2 points mAP@50, from single training runs on a small test set; repeated YOLOv9c-seg runs varied between 0.74 and 0.78 box mAP@50). **YOLOv9c-seg is used in the app** because it needs about 40% fewer parameters.

### Per-class results (YOLOv9c-seg, test split)

| Class | Test images | Instances | Mask recall | Mask mAP@50 | Mask mAP@50-95 |
|---|---|---|---|---|---|
| Defective | 37 | 61 | 0.787 | 0.812 | 0.633 |
| Dusty | 12 | 111 | 0.832 | 0.829 | 0.666 |
| Non-Defective | 33 | 385 | 0.784 | 0.790 | 0.641 |
| Physical-Damage | 29 | 86 | 0.814 | 0.811 | 0.395 |
| Electrical-Damage | 10 | 29 | 0.790 | 0.822 | 0.513 |
| Bird-drop | 6 | 145 | 0.405 | 0.431 | 0.205 |

Bird-drop is the weakest class for both models (mask recall about 0.4). Physical-Damage is detected reasonably at the standard IoU threshold, but its masks are less precise at stricter thresholds (mask mAP@50-95 about 0.40). Only 6 test images contain Bird-drop, so per-class figures are noisy.

---

## 💡 Insights & Learnings
- Comparing models under identical training settings matters: an earlier comparison with unequal epochs exaggerated the gap between the models.
- Per-class evaluation showed where the model is weak (Bird-drop) in a way the overall mAP does not.
- Connected a computer vision model to a Streamlit application for image-based inspection.

---

## 🧩 Challenges Faced
- Annotating small defect regions consistently.
- Class imbalance across images: only 6 of the 74 test images contain Bird-drop, and it has the lowest recall.
- Segmentation quality at strict IoU thresholds (mask mAP@50-95 is about 0.51 overall).

---

## 🖥️ Deployment

**Run the Streamlit app locally:**
```bash
cd app
streamlit run app.py
```

**App features:**
- Upload and preview solar panel images
- Defect detection and segmentation with the trained YOLOv9c-seg model
- Class-wise count of detected defects
- Download of the annotated output

## 🧮 Example Output

![Streamlit app showing detected solar panel defects](assets/app_screenshot.png)

*Streamlit app run on a test-split image, showing segmented defects and class-wise counts.*

Detected Classes Example:
- Bird Drop: 21
- Defective: 6
- Dusty: 1
---

## 🏁 Results

YOLOv9c-seg reached **0.780 box mAP@50 and 0.749 mask mAP@50** on the test split, detecting and segmenting 6 solar panel defect classes. The Streamlit app provides image-based inspection support.

## ⚠️ Limitations
- The test split is small (74 images) and results vary between training runs (YOLOv9c-seg box mAP@50 ranged from 0.74 to 0.78 across runs), so small differences between models are not conclusive.
- Bird-drop recall is low (about 0.4) for both models.
- The app processes uploaded images; it has not been tested on live video.

---

## 🧑‍💻 Author

- **Name:** Arshia Kauser Shahzaan
- **LinkedIn:** [linkedin.com/in/arshiakauser](https://www.linkedin.com/in/arshiakauser)
- **GitHub:** [github.com/arshiakauser](https://github.com/arshiakauser)
- **Email:** your.email@example.com

---

## 🪪 License

This project is available under the MIT License (see the `LICENSE` file).

---

## 🌟 Acknowledgements

- Dataset preparation via Roboflow
- YOLOv8 and YOLOv9 implementations by Ultralytics
- Streamlit for interactive app deployment
