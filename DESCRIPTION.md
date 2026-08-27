# Project Description & GitHub Metadata

## 📝 GitHub Repository "About" Short Description
> An end-to-end Machine Learning pipeline for Heart Disease Prediction using the UCI dataset, featuring Logistic Regression, Regularized Models (L1/L2/ElasticNet), and Random Forest.

---

## 🏷️ Recommended GitHub Topics / Tags
```
machine-learning
heart-disease-prediction
healthcare-ai
classification
scikit-learn
logistic-regression
random-forest
data-science
python
jupyter-notebook
uci-dataset
exploratory-data-analysis
```

---

## 📑 Project Abstract / Summary

### Title
**Predictive Analytics for Cardiovascular Disease Detection Using Supervised Machine Learning Algorithms**

### Abstract
Cardiovascular diseases (CVDs) remain one of the most prominent causes of morbidity and mortality worldwide. Timely and accurate detection can significantly reduce health complications and optimize therapeutic interventions. This project presents a structured machine learning pipeline developed to diagnose heart disease based on clinical and physiological attributes.

Using the standard UCI Heart Disease dataset (1,025 samples across 14 diagnostic parameters including age, sex, chest pain category, resting blood pressure, serum cholesterol, ECG readings, and exercise-induced markers), the workflow conducts rigorous Exploratory Data Analysis (EDA), categorical encoding, feature scaling, and stratified training. 

Multiple supervised classification algorithms were implemented and benchmarked:
- Standard Logistic Regression (Baseline)
- Ridge Logistic Regression ($L_2$ Regularization)
- Lasso Logistic Regression ($L_1$ Regularization & Feature Selection)
- ElasticNet Logistic Regression
- Hyperparameter-Tuned Random Forest Classifier

The models achieved classification accuracy rates exceeding **90%**, with the baseline and regularized linear models yielding an average **recall / sensitivity of ~98%** (minimizing critical false negatives), while the tuned Random Forest classifier demonstrated optimal diagnostic discrimination on hold-out test distributions.

---

## 📦 Files Included in Repository
- `Heart_Disease_Prediction.ipynb`: Complete executable workflow containing data visualization, preprocessing pipelines, model fitting, ROC-AUC comparisons, and evaluation matrices.
- `Heart_Disease_Prediction_File.pdf`: Formal project documentation report covering theoretical background, methodology, and empirical results.
- `README.md`: Structured technical documentation for repository visitors.
- `requirements.txt`: Python package manifest for easy reproduction.
