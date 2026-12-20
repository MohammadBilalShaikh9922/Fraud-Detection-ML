# 🛡️ FraudGuard — AI-Powered Credit Card Fraud Detection

<p align="center">
  <strong>AI Risk Intelligence | Machine Learning | Financial Analytics</strong>
</p>

<p align="center">
  An intelligent transaction analysis platform that uses machine learning to estimate fraud probability and identify potentially suspicious financial activity.
</p>

<p align="center">
  <a href="https://fraud-detection-ml-algfdrdkpx3wjw9nspeen8.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_LIVE_DEMO-Launch_FraudGuard-00C853?style=for-the-badge" alt="Live Demo">
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Machine_Learning-Random_Forest-00A98F?style=flat-square" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=flat-square&logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/Status-Deployed-success?style=flat-square" alt="Deployed">
</p>

---

## 🚀 Live Application

**Try FraudGuard:** [Launch Live Application](https://fraud-detection-ml-algfdrdkpx3wjw9nspeen8.streamlit.app/)

**GitHub Repository:** [Fraud-Detection-ML](https://github.com/MohammadBilalShaikh9922/Fraud-Detection-ML)

FraudGuard is deployed using Streamlit Community Cloud.

---

## 📌 Overview

FraudGuard is a machine-learning-based credit card fraud detection application developed to demonstrate how artificial intelligence and data analytics can help identify potentially fraudulent financial transactions.

The application uses a trained **Random Forest Classifier** to analyse transaction features and estimate the probability of fraud.

It combines machine learning, data preprocessing, model evaluation, and interactive data visualisation in one user-friendly dashboard.

### Project Highlights

- Individual transaction risk analysis.
- Machine-learning model performance dashboard.
- Batch transaction analysis using CSV uploads.
- Fraud probability estimation.
- Suspicious transaction flagging.
- Interactive data visualisations.
- Downloadable sample CSV template.
- Exportable batch analysis results.

---

## ✨ Features

### 1. Transaction Analysis

- Analyse individual transactions using 30 input features.
- Estimate the probability of fraudulent activity.
- Display transaction risk assessment.
- Quick Demo Mode to load sample transaction values.
- Manual transaction input functionality.

### 2. Model Intelligence

- View machine-learning model performance metrics.
- Explore classification evaluation results.
- Understand precision, recall, F1-score, and ROC-AUC.
- Interactive model performance visualisations.

### 3. Batch Risk Analysis

- Upload transaction datasets in CSV format.
- Automatically validate required columns.
- Analyse multiple transactions together.
- Calculate fraud probability for each transaction.
- Flag potentially suspicious transactions for review.
- Explore batch analysis charts.
- Download scored transaction reports.

### 4. Sample CSV Template

- Download a ready-to-use CSV template.
- Includes all 30 required input features.
- Simplifies the batch analysis process.

### 5. Interactive Dashboard

- Modern dark-themed user interface.
- Responsive dashboard layout.
- Interactive charts and visualisations.
- User-friendly transaction input controls.
- Dedicated analysis sections.
- Quick Start instructions.

---

## 🧠 Machine Learning Approach

FraudGuard uses a supervised machine-learning approach with a **Random Forest Classifier**.

### Dataset Information

The project uses the publicly available Credit Card Fraud Detection dataset from Kaggle.

| Dataset Property | Value |
|---|---:|
| Original transactions | 284,807 |
| Input features | 30 |
| Target variable | Class |
| Legitimate class | 0 |
| Fraudulent class | 1 |
| Selected model | Random Forest Classifier |

### Cleaned Dataset

After removing duplicate records:

| Property | Value |
|---|---:|
| Cleaned transactions | 283,726 |
| Duplicate records removed | 1,081 |
| Fraudulent transactions | 473 |

### Input Features

The model uses 30 numerical input features:

| Feature | Description |
|---|---|
| Time | Seconds elapsed since the first transaction |
| Amount | Transaction amount |
| V1–V28 | Anonymised numerical features generated using PCA |

**Important:** V1–V28 are anonymised PCA-transformed features. They cannot be directly obtained from ordinary credit card details or a transaction receipt.

### Model Development Workflow

```text
          CREDIT CARD DATASET
                   |
                   v
           DATA PREPROCESSING
                   |
                   v
         EXPLORATORY DATA ANALYSIS
                   |
                   v
          IMBALANCE HANDLING
                   |
                   v
            MODEL TRAINING
                   |
                   v
       RANDOM FOREST CLASSIFIER
                   |
                   v
           MODEL EVALUATION
                   |
                   v
          TRAINED MODEL SAVED
                   |
                   v
          STREAMLIT DASHBOARD
                   |
                   v
         TRANSACTION RISK ANALYSIS
```

---

## 📊 Model Performance

The selected Random Forest model achieved the following results on the project's test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | **99.938%** |
| Precision | **91.67%** |
| Recall | **69.47%** |
| F1-Score | **79.04%** |
| ROC-AUC | **97.72%** |
| Average Precision | **79.48%** |

### Performance Interpretation

- **Accuracy:** Overall proportion of correctly classified transactions.
- **Precision:** Proportion of predicted fraudulent transactions that were actually fraudulent.
- **Recall:** Proportion of actual fraudulent transactions identified by the model.
- **F1-Score:** Balance between precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between classes.
- **Average Precision:** Summarises precision-recall performance.

Because fraud detection datasets are highly imbalanced, accuracy alone is not sufficient to evaluate the model. Precision and recall are particularly important.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Jupyter Notebook | Model development and experimentation |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Scikit-learn | Machine learning |
| Imbalanced-learn | Handling class imbalance |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Plotly | Interactive visualisation |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Git & GitHub | Version control |
| Streamlit Community Cloud | Application deployment |

---

## 📂 Project Structure

```text
Fraud-Detection-ML/
│
├── app.py
│
├── models/
│   ├── best_fraud_model.joblib
│   ├── model_metadata.json
│   └── model_comparison.csv
│
├── requirements.txt
├── README.md
│
└── notebooks/
    └── Model_Training.ipynb
```

*The notebook filename above is illustrative. Your actual repository may contain a different filename or additional files.*

---

## ⚙️ Installation and Setup

Follow these steps to run FraudGuard locally.

### 1. Clone the Repository

```bash
git clone https://github.com/MohammadBilalShaikh9922/Fraud-Detection-ML.git
```

### 2. Navigate to the Project Directory

```bash
cd Fraud-Detection-ML
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## 📥 Batch CSV Input Format

The Batch Risk Analysis feature requires the following 30 columns:

```csv
Time,V1,V2,V3,V4,V5,V6,V7,V8,V9,V10,V11,V12,V13,V14,V15,V16,V17,V18,V19,V20,V21,V22,V23,V24,V25,V26,V27,V28,Amount
```

### CSV Requirements

- All 30 input feature columns are required.
- Values must be numeric.
- The `Class` column is not required for prediction.
- A sample CSV template can be downloaded directly from the live application.

---

## 🔍 How to Use FraudGuard

1. Open the [live application](https://fraud-detection-ml-algfdrdkpx3wjw9nspeen8.streamlit.app/).
2. Navigate to **Transaction Analysis**.
3. Use Quick Demo Mode to load sample transaction values.
4. Explore **Model Intelligence** to understand model performance.
5. Open **Batch Risk Analysis**.
6. Download the sample CSV template or upload your own compatible dataset.
7. Review transaction probabilities and flagged records.
8. Download the scored transaction report.

---

## 🎯 Project Objectives

- Apply machine learning to a financial security problem.
- Understand classification algorithms for fraud detection.
- Work with highly imbalanced datasets.
- Evaluate models using multiple performance metrics.
- Develop an interactive machine-learning application.
- Integrate data science with web application deployment.

---

## ⚠️ Limitations and Disclaimer

FraudGuard is an **educational and demonstration project** developed to showcase machine-learning concepts.

- It is not connected to any real bank or payment gateway.
- It does not process live financial transactions.
- It is not intended for production financial decisions.
- Anonymised V1–V28 features cannot be reconstructed from ordinary credit card information.
- Predictions are experimental estimates, not definitive fraud determinations.
- Transactions flagged for review require further investigation and human oversight.

The reported model performance is based on the project's test dataset and does not guarantee equivalent performance on real-world financial transactions.

---

## 🔮 Future Improvements

- SHAP-based model explainability.
- Improved fraud detection recall.
- Advanced anomaly detection techniques.
- Model monitoring and performance tracking.
- Real-time transaction data integration.
- API-based model serving.
- Enhanced analytics and reporting.

---

## 👨‍💻 Author

**Mohammad Bilal Shaikh**

Computer Engineering Student | AI & Machine Learning | Data Analytics

| Platform | Link |
|---|---|
| GitHub | [MohammadBilalShaikh9922](https://github.com/MohammadBilalShaikh9922) |
| Portfolio | [Personal Portfolio](https://mohammad-bilal-portfolio.onrender.com) |
| LinkedIn | [Connect on LinkedIn](https://www.linkedin.com/in/mohammad-bilal-shaikh-2a73b3327/) |
| Email | [bilalshaikh1339@gmail.com](mailto:bilalshaikh1339@gmail.com) |

---

<p align="center">
  <strong>🛡️ FraudGuard</strong>
  <br>
  <em>Turning Transaction Data into Risk Intelligence.</em>
  <br><br>
  ⭐ If you find this project interesting, consider giving the repository a star!
</p>
