# Heart Disease Risk Prediction - Machine Learning Project

**Author:** Amirhossein Bemani Vandish  
**Matriculation Number:** 100004278  
**Programme:** Data Science - Digital Health (M.Sc.)  
**Institution:** SRH University of Applied Sciences  
**Date:** February 2026

---

## Project Overview

This project implements a comparative analysis of four supervised machine learning algorithms for predicting heart disease risk from clinical and demographic data. The study evaluates **Logistic Regression**, **K-Nearest Neighbors (KNN)**, **Support Vector Machines (SVM)**, and **Random Forest** classifiers on the UCI Heart Disease dataset.

### Key Objectives

1. Preprocess and curate a heart disease dataset for ML analysis
2. Implement and evaluate four different ML paradigms
3. Compare model performance using clinical evaluation metrics
4. Identify the most important clinical features for prediction
5. Discuss interpretability vs. performance trade-offs for clinical deployment

---

## Dataset

**Source:** UCI Machine Learning Repository - Heart Disease Dataset

**Original Data:** 920 patient records from four institutions:
- Cleveland Clinic Foundation
- Hungarian Institute of Cardiology (Budapest)
- V.A. Medical Center (Long Beach, California)
- University Hospital (Zurich, Switzerland)

**Final Dataset:** 308 patients (after preprocessing and missing value removal)

### Features

The dataset includes 13 clinical and demographic variables:

| Feature | Description | Type |
|---------|-------------|------|
| `age` | Age in years | Continuous |
| `sex` | Biological sex | Categorical |
| `cp` | Chest pain type (4 categories) | Categorical |
| `trestbps` | Resting blood pressure (mm Hg) | Continuous |
| `chol` | Serum cholesterol (mg/dl) | Continuous |
| `fbs` | Fasting blood sugar > 120 mg/dl | Binary |
| `restecg` | Resting ECG results | Categorical |
| `thalach` | Maximum heart rate achieved | Continuous |
| `exang` | Exercise-induced angina | Binary |
| `oldpeak` | ST depression induced by exercise | Continuous |
| `slope` | Slope of peak exercise ST segment | Categorical |
| `ca` | Number of major vessels (0-3) | Discrete |
| `thal` | Thalassemia status | Categorical |

**Target Variable:** Binary classification (0 = no disease, 1 = disease present)

---

## Project Structure

project/
│
├── Heart-Disease-ML-Analysis.ipynb    # Main Jupyter notebook
├── heart_disease_uci.csv              # Dataset file
├── README.md                          # This file
│
└── results/                           # Generated outputs
    ├── figures/                       # Visualization outputs
    │   ├── target_distribution.png
    │   ├── age_distribution.png
    │   ├── correlation_matrix.png
    │   ├── confusion_matrices.png
    │   ├── knn_sensitivity.png
    │   ├── roc_curves.png
    │   └── feature_importance.png
    │
    └── Heart-Disease-Report.pdf       # Final analysis report

---

## Installation and Requirements

### Prerequisites

- Python 3.8 or higher
- Jupyter Notebook or JupyterLab

### Required Libraries

pip install pandas numpy matplotlib seaborn scikit-learn

Or install all dependencies at once:

pip install -r requirements.txt

**requirements.txt:**
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0

---

## Usage

### Step 1: Clone or Download the Project

Ensure you have the following files in your project directory:
- `Heart-Disease-ML-Analysis.ipynb`
- `heart_disease_uci.csv`

### Step 2: Launch Jupyter Notebook

jupyter notebook

Or using JupyterLab:

jupyter lab

### Step 3: Open the Notebook

Navigate to `Heart-Disease-ML-Analysis.ipynb` and open it.

### Step 4: Run the Analysis

Execute all cells in order:
- **Option 1:** Click "Run All" from the Cell menu
- **Option 2:** Press `Shift + Enter` to run cells one by one

### Step 5: Review Results

The notebook will generate:
- Statistical summaries and data exploration outputs
- 7 visualization figures
- Model performance metrics and comparison tables
- Feature importance analysis

---

## Methodology

### Data Preprocessing

1. **Binary Target Creation:** Transform multi-class severity (0-4) to binary (0 = no disease, 1 = disease)
2. **Categorical Encoding:** One-hot encoding with `drop_first=True` to avoid multicollinearity
3. **Missing Value Handling:** Complete-case analysis (removal of rows with missing values)
4. **Feature Scaling:** Z-score normalization using StandardScaler

### Model Training

**Train-Test Split:** 80% training, 20% test (stratified sampling)

**Models Evaluated:**

1. **Logistic Regression**
   - Linear probabilistic classifier
   - Max iterations: 1000
   - Provides interpretable coefficients

2. **K-Nearest Neighbors (KNN)**
   - Instance-based learning
   - Default k=5, optimized via sensitivity analysis (k=1 to 20)
   - Uses Euclidean distance

3. **Support Vector Machine (SVM)**
   - RBF kernel for non-linear decision boundaries
   - C=1.0, gamma='scale'
   - Maximum-margin classifier

4. **Random Forest**
   - Ensemble of 100 decision trees
   - Max depth: 10
   - Provides feature importance scores

### Evaluation Metrics

- **Accuracy:** Overall proportion of correct predictions
- **Precision:** Positive predictive value
- **Recall (Sensitivity):** True positive rate
- **F1-Score:** Harmonic mean of precision and recall
- **AUC-ROC:** Area under the receiver operating characteristic curve

---

## Key Results

### Model Performance Summary

| Model | Accuracy | Precision | Recall | F1-Score | AUC |
|-------|----------|-----------|--------|----------|-----|
| Logistic Regression | ~80% | ~79% | ~79% | ~79% | ~0.90 |
| KNN (k=5) | ~84% | ~83% | ~83% | ~83% | ~0.88 |
| SVM (RBF) | ~84% | ~81% | ~86% | ~83% | ~0.92 |
| Random Forest | ~81% | ~79% | ~79% | ~79% | ~0.91 |

*Note: Exact values depend on random seed and data split*

### Key Findings

1. **Best Overall Performance:** Random Forest and SVM achieved the highest AUC scores (~0.90-0.92)
2. **Highest Sensitivity:** SVM attained the highest recall (~86%), minimizing false negatives
3. **Optimal KNN Parameter:** k=15 achieved peak performance in sensitivity analysis
4. **Most Important Features:** Age, cholesterol levels, chest pain type, and maximum heart rate

### Clinical Implications

- All models demonstrated strong discriminative performance (accuracy >80%, AUC >0.85)
- Random Forest offers superior accuracy while maintaining acceptable interpretability via feature importance
- SVM's high recall makes it suitable for screening applications where missing diseased patients is costly
- Logistic Regression provides competitive performance with full interpretability for clinical trust

---

## Visualizations

The notebook generates 7 professional-grade figures:

1. **Target Distribution:** Class balance visualization (disease vs. no disease)
2. **Age Distribution:** Histogram comparing age patterns by disease status
3. **Correlation Matrix:** Heatmap of numeric feature correlations
4. **Confusion Matrices:** 2×2 grid showing classification errors for all four models
5. **KNN Sensitivity Analysis:** Accuracy vs. k parameter (1-20)
6. **ROC Curves:** Comparative ROC analysis with AUC values
7. **Feature Importance:** Top 15 most influential features from Random Forest

---

## Reproducibility

### Random Seed

All models use `random_state=42` for reproducibility:
- Train-test split
- Logistic Regression
- SVM
- Random Forest

### Environment

The notebook was developed and tested on:
- Python 3.8+
- scikit-learn 1.0+
- pandas 1.3+
- numpy 1.21+
- matplotlib 3.4+
- seaborn 0.11+

---

## Limitations and Future Work

### Current Limitations

1. **Sample Size:** Moderate dataset (308 patients) may limit generalizability
2. **Single Split:** Single train-test split rather than k-fold cross-validation
3. **Hyperparameter Tuning:** Limited optimization; grid search could improve performance
4. **Missing Data:** Complete-case analysis may introduce selection bias
5. **Temporal Validation:** Cross-sectional data; prospective validation needed

### Future Directions

1. **External Validation:** Test on independent datasets from different populations
2. **Advanced Methods:** Explore gradient boosting (XGBoost, LightGBM), deep learning
3. **Explainability:** Apply SHAP or LIME for model interpretation
4. **Clinical Integration:** Prospective studies to evaluate real-world clinical utility
5. **Feature Engineering:** Investigate interaction terms and polynomial features
6. **Longitudinal Analysis:** Incorporate time-series data for disease progression modeling

---

## References

1. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). Heart Disease Data Set. UCI Machine Learning Repository. https://archive.ics.uci.edu/ml/datasets/Heart+Disease

2. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.

3. Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning (2nd ed.). Springer.

4. Deo, R. C. (2015). Machine learning in medicine. Circulation, 132(20), 1920-1930.

5. World Health Organization. (2021). Cardiovascular diseases (CVDs) fact sheet. https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)

---

## License

This project is for academic purposes only. The dataset is publicly available from the UCI Machine Learning Repository under its respective license.

---

## Contact

**Amirhossein Bemani Vandish**  
Student, M.Sc. Data Science - Digital Health  
SRH University of Applied Sciences  
Matriculation Number: 100004278

For questions or collaboration inquiries, please contact through the university portal.

---

## Acknowledgments

- UCI Machine Learning Repository for providing the Heart Disease dataset
- Cleveland Clinic Foundation, Hungarian Institute of Cardiology, V.A. Medical Center, and University Hospital Zurich for original data collection
- SRH University of Applied Sciences for academic support
- scikit-learn development team for the machine learning library

---

**Last Updated:** February 2026