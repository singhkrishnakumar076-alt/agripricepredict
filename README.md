# 🏦 Loan Approval Prediction System & Credit Scoring Engine

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?style=for-the-badge&logo=streamlit)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green?style=for-the-badge&logo=xgboost&logoColor=white)
![Status](https://img.shields.io/badge/Status-Academic--Ready-success?style=for-the-badge)

**An end-to-end credit solvency evaluation pipeline and scoring engine. Built with supervised machine learning estimators, domain-driven feature engineering, robust scaling, deterministic financial guardrails, and an interactive Streamlit dashboard.**

[🏗️ Architecture](#-system-architecture) • [📊 Model Performance](#-model-training--performance) • [🚀 Quick Start](#-quick-start) • [📂 Folder Structure](#-folder-structure)

</div>

---

## 📋 Project Overview

Financial institutions face significant default risks when evaluating loan applications. Traditional manual review processes are resource-intensive, slow, and prone to underwriting bias.

This project implements a complete, end-to-end Machine Learning solution to automate credit solvency scoring, classifying applicants as **Approved (1)** or **Rejected (0)**. The pipeline features automated data validation, domain-driven feature engineering, and robust scaling to handle outliers. The trained models are served through an interactive, multi-page **Streamlit Web Dashboard** featuring a database explorer, real-time prediction form, feature weights explanation, and dynamic performance curves.

This project was developed as part of an academic submission for the **MNNIT Allahabad Internship Project** by **Team CodeX1**.

---

## 🏗️ System Architecture

The following diagram illustrates the flow of data through the system, from raw dataset ingestion and preprocessing, through model selection and serialization, to real-time interactive inference in the Streamlit application.

```mermaid
graph TD
    %% Dataset Ingestion
    A[Raw Dataset: loan_data.csv] --> B[Data Cleaning & Prep]
    
    %% Preprocessing
    B --> C[Label Encode: Employment Status]
    B --> D[Domain Feature Engineering]
    
    %% Formulas
    D --> D1["Income to Loan Ratio"]
    D --> D2["Debt Service"]
    
    %% Scaling
    C --> E[Numerical Scaler: RobustScaler]
    D1 --> E
    D2 --> E
    
    %% Split & Model
    E --> F[Stratified Train/Val/Test Split]
    F --> G[Model Training & Baseline Comparison]
    G --> G1[Logistic Regression]
    G --> G2[Random Forest Classifier]
    G --> G3[XGBoost Classifier]
    
    %% Serialization
    G2 -->|Selected Estimator| H[Serialized Artifacts: Model/ directory]
    H --> H1[best_model.pkl]
    H --> H2[scaler.pkl]
    H --> H3[encoder.pkl]
    H --> H4[feature_columns.pkl]
    
    %% Streamlit App UI
    H1 & H2 & H3 & H4 --> I[Streamlit Dashboard]
    J[User Form Inputs] --> K{Deterministic Guardrails}
    K -->|LTI > 6.0x or DTI > 65%| L[Auto-Rejection Block]
    K -->|Compliant Profile| M[Real-time Preprocessing]
    E -.->|Transform| M
    M --> N[ML Inference Engine]
    H1 -.->|Predict Proba| N
    N --> O[Interactive Prediction Report]
```

---

## ✨ Key System Features

- **End-to-End Data Pipeline**: Standardizes, cleans, encodes categorical variables, and transforms data for machine learning estimators.
- **Domain-Driven Feature Engineering**:
  - **Income-to-Loan Ratio**: Computes the borrowing size relative to income.
    $$\text{Income to Loan Ratio} = \frac{\text{Annual Income}}{\text{Loan Amount} + 1}$$
  - **Debt Service**: Estimates absolute monthly/annual debt service commitment based on the Debt-to-Income (DTI) ratio.
    $$\text{Debt Service} = \text{Annual Income} \times \left(\frac{\text{DTI Ratio}}{100}\right)$$
- **Numerical Scaling**: Uses `RobustScaler` (scaling by median and IQR) to protect the model from high variance and outlier distortion in raw financial fields.
- **Deterministic Underwriting Guardrails**: Applies strict regulatory boundaries on input features before model inference:
  - **Debt-to-Income (DTI) Ceiling**: Rejects applications instantly if DTI > 65.0%.
  - **Loan-to-Income (LTI) Ceiling**: Rejects applications instantly if LTI ratio exceeds 6.0x.
- **Interactive Multi-Page Streamlit App**:
  - **🎯 Loan Prediction Form**: Real-time evaluation of applicant credit profiles with a gauge chart of approval probability and confidence levels.
  - **📊 Dataset Summary**: Visualizes dataset metrics, portfolio breakdown, and includes an interactive table to search, filter, and export the 24,000-row database to CSV.
  - **🧠 Model Insights**: Displays feature importance rankings to explain what variables influence the model decisions.
  - **📈 Performance Curves**: Displays live evaluation metrics on held-out test data, including confusion matrices and ROC curves.
  - **🎓 Project Information**: Details the underlying methodology, underwriting rules, and academic team credentials.

---

## 📊 Model Training & Performance

The training notebook evaluates three supervised estimators on stratified splits:

### 1. Baseline Classifier Comparison (Validation Set)

| Estimator | Accuracy | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost Classifier** | **97.03%** | **96.37%** | **97.06%** | **95.69%** |
| **Random Forest Classifier** | **96.89%** | **96.22%** | **96.61%** | **95.83%** |
| **Logistic Regression** | 84.97% | 81.74% | 81.99% | 81.49% |

### 2. Final Deployment Estimator Performance (Held-out Test Set)

The serialized **Random Forest Classifier** was selected and achieved the following metrics on the test split:

- **Accuracy**: 96.25%
- **F1-Score**: 95.46%
- **ROC-AUC**: 0.9664

> [!NOTE]
> The Random Forest model provides excellent generalization capacity, matching XGBoost within 0.15% validation F1 score while offering higher robustness and lower risk of overfitting on categorical variables.

---

## 📂 Folder Structure

```
Loan_Approval_Prediction_System/
│
├── Dataset/
│   ├── raw/                        # Raw dataset (24,000 applicant rows)
│   │   └── loan_data.csv
│   ├── processed/                  # Preprocessed output dataset
│   │   └── loan_processed.csv
│   └── README.md                   # Dataset ingestion metadata and schema
│
├── Notebook/
│   └── Loan_Approval_Prediction.ipynb  # Model training & comparison notebook
│
├── Model/
│   ├── best_model.pkl              # Serialized Random Forest classifier
│   ├── scaler.pkl                  # Serialized RobustScaler configuration
│   ├── encoder.pkl                 # Serialized LabelEncoder mapping
│   └── feature_columns.pkl         # Serialized feature column list
│
├── Streamlit_App/
│   ├── app.py                      # Main Streamlit dashboard script
│   ├── prediction.py               # Inference helper script
│   ├── preprocessing.py            # Real-time transformation script
│   ├── utils.py                    # Layout styling, headers & footers
│   └── requirements.txt            # App-specific python packages
│
├── Documentation/                  # Academic evaluation reports & artifacts
│   ├── Report MNNIT.pdf            # Detailed project documentation report
│   ├── Loan Approval Prediction System using Machine Learning.pdf
│   └── Front_Page_MNNIT.pdf        # Project title page
│
├── requirements.txt                # Global project dependencies
└── .gitignore                      # Git ignore configurations
```

---

## 🚀 Quick Start

### 1. Setup Environment

Clone the repository and install all required python libraries:

```bash
# Clone the repository
git clone https://github.com/MrCaptain-0/Loan_Approval_Prediction_System.git
cd Loan_Approval_Prediction_System

# Create a virtual environment (Recommended)
python -m venv venv
venv\Scripts\activate   # On Windows
source venv/bin/activate # On Unix/macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Train and Serialize Models

To run the training pipeline, compile EDA charts, evaluate baselines, and re-export the serialized `.pkl` estimators, run the Jupyter Notebook:

```bash
# Start jupyter lab or notebook
jupyter notebook Notebook/Loan_Approval_Prediction.ipynb
```
Run all cells in sequence to generate the files in the `Model/` directory.

### 3. Launch the Streamlit Dashboard

Run the Streamlit app to interact with the dashboard:

```bash
streamlit run Streamlit_App/app.py
```

Open `http://localhost:8501` in your browser.

---

## 🎓 Academic Credentials

- **Institution**: Motilal Nehru National Institute of Technology (MNNIT), Allahabad
- **Course**: AI and ML Internship
- **Project Title**: Loan Approval Credit Scoring Engine Using Supervised Estimators
- **Team**: CodeX1

---

## 📝 License

This project is licensed under the MIT License. Feel free to copy, modify, and build upon this repository.
