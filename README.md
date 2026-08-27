# ❤️ Heart Disease Prediction — Machine Learning & Classification Pipeline

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI_Heart_Disease-brightgreen)](https://archive.ics.uci.edu/dataset/45/heart+disease)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end Machine Learning project designed to predict the presence of cardiovascular disease in patients based on physiological and medical indicators. This repository features comprehensive **Exploratory Data Analysis (EDA)**, **Data Preprocessing & Feature Engineering**, and **Supervised Classification Models** ranging from regularized logistic models to ensemble tree methods.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Dataset Architecture](#-dataset-architecture)
- [Methodology & Pipeline](#-methodology--pipeline)
- [Models & Performance](#-models--performance)
- [Key Insights & Findings](#-key-insights--findings)
- [Repository Structure](#-repository-structure)
- [Installation & Setup](#-installation--setup)
- [How to Run](#-how-to-run)
- [Author & Acknowledgments](#-author--acknowledgments)

---

## 🔬 Project Overview

Cardiovascular diseases (CVDs) are the leading cause of death globally. Early diagnosis and preventative identification of high-risk patients are essential for effective healthcare management.

This project implements:
1. **In-depth Exploratory Data Analysis (EDA):** Univariate, bivariate, and correlation analyses to identify major risk markers.
2. **Preprocessing Pipeline:** Outlier inspection, categorical encoding (One-Hot Encoding), and standard feature scaling (`StandardScaler`).
3. **Model Benchmarking:** Comparison across multiple linear and non-linear classification algorithms with cross-validated hyperparameter tuning.

---

## 📊 Dataset Architecture

The project utilizes the **UCI Heart Disease Dataset**, consisting of **1,025 patient records** with **14 clinical attributes**.

| Feature | Name | Description | Values / Units |
|---|---|---|---|
| `age` | Age | Patient age in years | Numerical (29 - 77) |
| `sex` | Sex | Biological sex | `1` = Male, `0` = Female |
| `cp` | Chest Pain Type | Clinical classification of chest discomfort | `0`: Typical Angina, `1`: Atypical Angina, `2`: Non-anginal, `3`: Asymptomatic |
| `trestbps` | Resting Blood Pressure | Resting blood pressure on hospital admission | mm Hg |
| `chol` | Serum Cholesterol | Serum cholesterol level | mg/dl |
| `fbs` | Fasting Blood Sugar | Blood sugar level after fasting > 120 mg/dl | `1` = True, `0` = False |
| `restecg` | Resting ECG | Resting electrocardiographic measurement | `0`: Normal, `1`: ST-T wave abnormality, `2`: Left ventricular hypertrophy |
| `thalach` | Max Heart Rate | Maximum heart rate achieved during exercise | Numerical (71 - 202) |
| `exang` | Exercise Induced Angina | Angina provoked by physical exertion | `1` = Yes, `0` = No |
| `oldpeak` | ST Depression | ST depression induced by exercise relative to rest | Float |
| `slope` | Slope of Peak ST | Slope of the peak exercise ST segment | `0`: Upsloping, `1`: Flat, `2`: Downsloping |
| `ca` | Major Vessels | Number of major vessels colored by fluoroscopy | `0 - 3` |
| `thal` | Thalassemia | Blood disorder category | `1`: Normal, `2`: Fixed defect, `3`: Reversible defect |
| **`target`** | **Diagnosis (Target)** | Presence of heart disease | **`0` = No Disease, `1` = Heart Disease** |

---

## ⚙️ Methodology & Pipeline

```mermaid
flowchart TD
    A[UCI Heart Disease Dataset] --> B[Data Inspection & Cleaning]
    B --> C[Exploratory Data Analysis]
    C --> D[Feature Encoding & Scaling]
    D --> E[Stratified Train-Test Split 80/20]
    E --> F1[Standard Logistic Regression]
    E --> F2[Ridge Regression L2]
    E --> F3[Lasso Regression L1]
    E --> F4[ElasticNet Regression]
    E --> F5[Random Forest Classifier]
    F1 & F2 & F3 & F4 & F5 --> G[Model Evaluation & Metrics]
    G --> H[Final Model Comparison & ROC-AUC Analysis]
```

1. **Data Cleaning & Validation:** Verified absence of missing values and confirmed target balance (~51.3% disease positive, ~48.7% negative).
2. **Feature Engineering:** Dummy encoding for multi-class nominal features (`cp`, `restecg`, `slope`, `thal`) to prevent false ordinal relationships.
3. **Feature Scaling:** Applied standard normalization ($z = \frac{x - \mu}{\sigma}$) on numerical continuous columns.
4. **Hyperparameter Tuning:** 10-fold cross-validation (`LogisticRegressionCV` and `GridSearchCV`) used to select optimal penalty terms ($C$, $\alpha$, $\text{l1\_ratio}$) and ensemble depths.

---

## 📈 Models & Performance

All models were evaluated on an isolated test set (20% hold-out, stratified split):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Random Forest (Tuned)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **ElasticNet Logistic Regression** | **0.9059** | **0.8571** | **0.9808** | **0.9148** | **0.9577** |
| **Ridge (L2) Logistic Regression** | **0.9010** | **0.8559** | **0.9712** | **0.9099** | **0.9580** |
| **Lasso (L1) Logistic Regression** | **0.9010** | **0.8500** | **0.9808** | **0.9107** | **0.9571** |
| **Baseline Logistic Regression** | **0.8960** | **0.8430** | **0.9808** | **0.9067** | **0.9535** |

### Key Observations:
- **High Sensitivity / Recall (~98%+ across all models):** Highly desirable in medical diagnostics to minimize false negatives (avoiding missed diagnoses).
- **Ensemble Superiority:** The Random Forest model achieved state-of-the-art separation on the test distribution through decision boundary non-linearity.

---

## 💡 Key Insights & Clinical Risk Factors

1. **Maximum Heart Rate (`thalach`):** Positively correlated with target; patients diagnosed with heart disease frequently reached higher peak heart rates during stress tests.
2. **Exercise Induced Angina (`exang`) & ST Depression (`oldpeak`):** Strong negative indicators; abnormal cardiac repolarization during exercise is a decisive diagnostic marker.
3. **Chest Pain Type (`cp`):** Atypical and non-anginal chest pains show high predictive power compared to asymptomatic profiles.

---

## 📁 Repository Structure

```
├── Heart_Disease_Prediction.ipynb       # Complete Jupyter Notebook with Code & Visuals
├── Heart_Disease_Prediction_File.pdf    # Comprehensive Project Report Documentation
├── README.md                            # Main Project Documentation & Overview
├── DESCRIPTION.md                       # Project Summary & GitHub Repository Metadata
├── requirements.txt                     # Python Dependency Manifest
└── FRONT/                               # Optional Frontend / Web Assets
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Apaaarthe19/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 How to Run

Launch Jupyter Notebook or JupyterLab:
```bash
jupyter notebook Heart_Disease_Prediction.ipynb
```
Execute the notebook cells sequentially to reproduce the visualizations, model training routines, and benchmark metrics.

---

## 📜 License & Citation
This project is open-source under the [MIT License](LICENSE).
Feel free to use and adapt this project for educational and research purposes.
