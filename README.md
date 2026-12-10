# Flood Prediction Using Semi-Supervised Learning

An interactive machine learning project that explores semi-supervised learning techniques for flood-risk classification and provides predictions through a Streamlit web application.

[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-black?logo=github)](https://github.com/youssi12/flood-prediction-semi-supervised)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit)](https://flood-prediction-semi-supervised-nskdnmbeuvu5sszbcrnhlu.streamlit.app/)

## Project Overview

Flood prediction is an important application of machine learning that can help identify areas with a higher potential for flooding.

This project investigates the use of **semi-supervised learning**, which combines a small amount of labeled data with a larger amount of unlabeled data to train predictive models.

The main objective is to compare different semi-supervised learning algorithms, evaluate their performance under different labeling conditions, select the best-performing configuration, and deploy it in an interactive web application.

## Objectives

- Explore semi-supervised learning techniques for flood prediction.
- Prepare and preprocess a flood-related dataset.
- Experiment with different algorithms and hyperparameters.
- Compare model performance under different proportions of labeled data.
- Identify the best-performing configuration using evaluation metrics.
- Deploy the selected model in an interactive Streamlit application.

## Dataset

The project uses the Kaggle Playground Series S4E5 Flood Prediction dataset.

The original training dataset contains approximately 1.1 million observations and 20 input features, along with a continuous target variable named `FloodProbability`.

For the experimental study, a representative sample of 20,000 observations was used.

The continuous target was converted into a binary classification target using a threshold of 0.5.

## Methodology

### 1. Data Preprocessing

The preprocessing stage includes:

- Data inspection and quality verification.
- Missing-value and duplicate checks.
- Outlier detection and IQR-based clipping.
- Feature standardization.
- Exploratory data analysis and dimensionality reduction using PCA.

### 2. Semi-Supervised Learning Algorithms

The project investigates three main approaches:

**Self-Training**
- Logistic Regression
- Random Forest
- Gaussian Naive Bayes
- K-Nearest Neighbors

Different confidence thresholds were evaluated to study their influence on pseudo-label generation.

**Label Spreading**
- Different neighborhood sizes (k).
- Different propagation parameters (alpha).

**Label Propagation**
- Different neighborhood sizes (k).

### 3. Experimental Protocol

The experiments compare different proportions of labeled training data:

- 1%
- 5%
- 10%
- 20%

Three random label masks were used for each labeling proportion to study the stability of the results.

In total, 21 model configurations were evaluated across the experimental settings.

### 4. Model Evaluation

The models were evaluated using several classification metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

The comparative study was used to identify the best-performing configuration.

## Best Model

The selected configuration was **Self-Training with Logistic Regression**.

Its main experimental settings were:

- Base classifier: Logistic Regression
- Regularization parameter: C = 1
- Confidence threshold: 0.8
- Labeled data proportion: 20%

Reported final evaluation results:

| Metric | Score |
|---|---:|
| Accuracy | 0.8630 |
| F1-score | 0.8625 |
| ROC-AUC | 0.9227 |

These results correspond to the evaluation protocol described in the project report. The test set was also used during configuration selection, which is an acknowledged experimental limitation.

## Web Application

The selected trained model is saved as a Joblib artifact and integrated into a Streamlit application.

The application allows users to provide new flood-related input features and obtain model predictions.

**Live application:**  
https://flood-prediction-semi-supervised-nskdnmbeuvu5sszbcrnhlu.streamlit.app/

## Project Structure

```text
flood-prediction-semi-supervised/
│
├── app.py
├── flood_model.joblib
├── flood.csv
├── flood_semi_supervised.ipynb
├── requirements.txt
├── README.md
├── results.csv
├── results_summary.csv
└── figures/
```

## Installation and Execution

### Requirements

- Python 3.10 or later (use a compatible version for the project dependencies).
- pip

### 1. Clone the repository

```bash
git clone https://github.com/youssi12/flood-prediction-semi-supervised.git
cd flood-prediction-semi-supervised
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

Activate it on Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

## Repository Contents

| File | Description |
|---|---|
| `app.py` | Streamlit application |
| `flood_model.joblib` | Saved trained model artifact |
| `flood_semi_supervised.ipynb` | Data analysis, preprocessing, experiments and evaluation |
| `flood.csv` | Processed experimental dataset |
| `results.csv` | Experimental results |
| `results_summary.csv` | Aggregated results |
| `figures/` | Project visualizations |
| `requirements.txt` | Python dependencies |

## Limitations

- The experiments use a sample of the original dataset.
- Only three random label masks were evaluated.
- The study does not establish the improvement over an equivalent supervised-only baseline.
- Model selection and final evaluation reused the same test set, potentially producing optimistic performance estimates.
- The binary classification threshold and application risk-level cut-offs are design choices.
- The dataset does not provide geographical or temporal information, so the application should be considered an educational screening tool rather than an operational flood forecasting system.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Joblib
- Jupyter Notebook
- Streamlit
- Git and GitHub

## Authors

**Oulahcene Yousra & Zergoug Yakout**

Academic Year: 2026/2027

Computer Science – Machine Learning Mini Project
