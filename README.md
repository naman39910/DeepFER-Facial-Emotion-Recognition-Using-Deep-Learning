
# DeepFER: Facial Emotion Recognition Using Deep Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow)
![CNN](https://img.shields.io/badge/Model-CNN-green)
![Computer Vision](https://img.shields.io/badge/Domain-Computer%20Vision-purple)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview

DeepFER is an end-to-end Computer Vision and Deep Learning project designed to recognize human facial expressions and classify them into seven emotion categories using Convolutional Neural Networks (CNN).

The project uses facial images of 48 × 48 pixels in grayscale format to train and evaluate deep learning models. It includes Exploratory Data Analysis (EDA), image preprocessing, dataset quality checks, duplicate detection, model development, performance evaluation, and model explainability.

The primary objective is to develop a reproducible facial emotion classification pipeline and evaluate its performance across both majority and minority emotion classes.

## 🎯 Problem Statement

Facial expressions provide visual cues that can be used in human-computer interaction and other interactive applications.

The objective of this project is to build a deep learning model that automatically identifies facial expressions and predicts one of seven emotion categories.

### Emotion Categories

1. Angry
2. Disgust
3. Fear
4. Happy
5. Neutral
6. Sad
7. Surprise

## 💼 Potential Applications

- Human-Computer Interaction (HCI)
- Customer Experience and Feedback Analytics
- Adaptive Learning Platforms
- Interactive Smart Assistants
- Well-being Research and Support Tools

*Note: Facial expressions do not necessarily represent a person's actual emotional state. This project is an educational image-classification prototype, not a clinical or psychological assessment tool.*

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| TensorFlow / Keras | Deep Learning Framework |
| CNN | Facial Emotion Classification |
| NumPy | Numerical Computation |
| Pandas | Data Manipulation |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| PIL (Pillow) | Image Processing |
| Scikit-learn | Data Splitting and Evaluation |
| Google Colab | Model Development and Training |
| Google Drive | Dataset and Model Storage |

## 📂 Dataset Description

The project uses a facial emotion recognition dataset containing grayscale facial images organized into training and validation folders.

### Dataset Statistics

| Description | Count |
|---|---:|
| Total Images Audited | 35,887 |
| Training Images | 28,821 |
| Validation Images | 7,066 |
| Image Dimensions | 48 × 48 |
| Image Format | JPG |
| Color Mode | Grayscale |
| Emotion Classes | 7 |

### Class Distribution

| Emotion | Training Images | Validation Images |
|---|---:|---:|
| Angry | 3,993 | 960 |
| Disgust | 436 | 111 |
| Fear | 4,103 | 1,018 |
| Happy | 7,164 | 1,825 |
| Neutral | 4,982 | 1,216 |
| Sad | 4,938 | 1,139 |
| Surprise | 3,205 | 797 |

### Dataset Quality Checks

- Audited image integrity and readability.
- Verified image dimensions and grayscale format.
- Identified 1,853 exact duplicate occurrences using MD5 hashing.
- Removed conflicting-label duplicates.
- Prevented exact-hash overlap between training and evaluation datasets.
- Investigated class imbalance before model development.

## 🔍 Exploratory Data Analysis (EDA)

EDA was performed to understand dataset characteristics and identify patterns affecting model performance.

Key activities included:

- Univariate and multivariate analysis.
- Emotion-wise image distribution.
- Image brightness and contrast analysis.
- Image dimension and file-size analysis.
- Duplicate image analysis.
- Statistical analysis of image characteristics.
- Visualization of emotion class imbalance.

The analysis showed that simple image brightness and contrast measurements were insufficient to distinguish emotion classes reliably. Therefore, CNN-based spatial feature extraction was used.

## ⚙️ Project Workflow

1. Import Required Libraries
2. Load and Extract Dataset
3. Perform Dataset Auditing
4. Handle Duplicate Images
5. Conduct Exploratory Data Analysis
6. Perform Image Preprocessing
7. Normalize Pixel Values
8. Apply Data Augmentation
9. Handle Class Imbalance
10. Build Baseline CNN Model
11. Develop Reference-Style FER CNN
12. Evaluate EfficientNetB0 Transfer Learning
13. Compare Model Performance
14. Select the Best Performing Model
15. Perform Model Explainability
16. Save and Reload the Final Model
17. Validate Predictions on Unseen Test Images

## 🧠 Deep Learning Models

Three model approaches were investigated:

### 1. Baseline CNN

A basic Convolutional Neural Network was developed to establish baseline performance.

### 2. Reference-Style FER CNN

A deeper CNN architecture was developed to learn spatial facial features and improve emotion classification performance.

This model achieved the best tuning-validation macro F1-score and was selected as the final model.

### 3. EfficientNetB0 Transfer Learning

EfficientNetB0 with ImageNet pretrained weights was evaluated as a transfer learning approach.

The model was used as a comparison rather than the final selection because its performance was lower on this particular dataset.

## 📊 Model Performance Evaluation

Models were compared using macro F1-score on the tuning-validation dataset.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline CNN | 50.64% | 41.61% |
| Reference-Style FER CNN | 65.10% | 63.09% |
| EfficientNetB0 | 32.40% | 24.80% |

### Final Model Performance

The Reference-Style FER CNN was selected based on its tuning-validation macro F1-score.

Performance on the untouched held-out test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 65.9% |
| Macro Precision | 63.4% |
| Macro Recall | 60.8% |
| Macro F1-Score | 61.5% |

### Why Macro F1-Score?

The dataset has significant class imbalance, especially in the Disgust category.

Accuracy alone may not reflect the model's ability to classify minority classes.

Macro F1 calculates the F1-score independently for each emotion and gives equal importance to every class.

Therefore, macro F1 was used as the primary model-selection metric.

## 🔬 Model Explainability

Occlusion Sensitivity was implemented to understand which image regions influence model predictions.

The technique works by:

1. Generating a prediction for an original facial image.
2. Hiding small image regions one by one.
3. Measuring the change in prediction confidence.
4. Creating an importance heatmap.

Regions where occlusion causes a greater confidence reduction are considered more influential for that prediction.

This provides a basic visual explanation of the CNN's decision process.

## 💾 Model Saving and Validation

The selected model was saved using TensorFlow's native `.keras` format.

Additional artifacts include:

- Trained model file.
- Model performance comparison CSV.
- Run metadata JSON.
- Final evaluation metrics.

The saved model was subsequently reloaded and tested on sample images to validate its functionality.

## 🚀 How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/naman39910/DeepFER-Facial-Emotion-Recognition-Using-Deep-Learning.git
```

### Step 2: Navigate to the Project Directory

```bash
cd DeepFER-Facial-Emotion-Recognition-Using-Deep-Learning
```

### Step 3: Open the Notebook

Open the following notebook in Google Colab:

`DeepFER_Facial_Emotion_Recognition_Using_Deep_Learning.ipynb`

### Step 4: Upload the Dataset

Upload the dataset ZIP file:

`Face Emotion Recognition Dataset.zip`

Place it in your Google Drive so the notebook can locate it.

### Step 5: Execute the Notebook

Run the notebook cells sequentially.

A GPU-enabled Google Colab runtime is recommended for model training.

**Important:** The notebook expects the dataset ZIP file in Google Drive. The saved model and output artifacts are also written to Google Drive.

## ⚠️ Limitations

- The dataset contains low-resolution 48 × 48 grayscale images.
- Significant class imbalance exists.
- Fear and Disgust remain challenging emotion categories.
- Lighting, pose, image quality, and expression variations can affect predictions.
- Exact duplicate removal cannot guarantee the absence of same-person or near-duplicate leakage because person identifiers are unavailable.
- The model has not been validated for clinical, security, hiring, or other high-stakes applications.

## 🔮 Future Enhancements

- Develop real-time facial emotion recognition using a webcam.
- Build an interactive application using Streamlit.
- Explore improved CNN architectures.
- Investigate more advanced class imbalance techniques.
- Improve generalization using additional facial datasets.
- Optimize inference speed for real-time applications.
- Evaluate model fairness and robustness across diverse populations.

## 👨‍💻 Author

**Naman**

GitHub: [@naman39910](https://github.com/naman39910)

## 📌 Repository

[DeepFER – Facial Emotion Recognition Using Deep Learning](https://github.com/naman39910/DeepFER-Facial-Emotion-Recognition-Using-Deep-Learning)

---

⭐ If you find this project useful, consider giving the repository a star!
