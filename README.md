# 🛡️ FraudGuard – AI-Powered Credit Card Fraud Detection

\<p align="center">   \<strong>AI Risk Intelligence | Machine Learning | Financial Transaction Analysis\</strong> \</p>

\<p align="center">   An interactive machine-learning application that analyses financial transactions and identifies potentially suspicious activity using a trained Random Forest classification model. \</p>

\<p align="center">   🚀 \*\*Live Application:\*\*     [https://fraud-detection-ml-algfdrdkpx3wjw9nspeen8.streamlit.app/](https://fraud-detection-ml-algfdrdkpx3wjw9nspeen8.streamlit.app/) \</p>

---

## 📌 Project Overview

**FraudGuard** is a machine-learning-based credit card fraud detection application developed to demonstrate how artificial intelligence and data analytics can help identify potentially fraudulent financial transactions.

The application uses a trained **Random Forest Classifier** to analyse transaction features and estimate the probability of fraud.

It provides an interactive dashboard where users can:

- Analyse individual transactions.
- Explore machine-learning model performance.
- Upload CSV files for batch transaction analysis.
- Identify transactions that require further investigation.
- Download sample transaction templates and analysis results.

The project focuses on applying machine learning, data preprocessing, classification, and interactive data visualisation to a real-world financial security problem.

## 🚀 Live Demo

**Try FraudGuard here:**

👉 [https://fraud-detection-ml-algfdrdkpx3wjw9nspeen8.streamlit.app/](https://fraud-detection-ml-algfdrdkpx3wjw9nspeen8.streamlit.app/)

The application is deployed using Streamlit Community Cloud.

## ✨ Key Features

### 1. Transaction Analysis

- Analyse individual financial transactions.
- Input transaction time, amount, and anonymised features.
- Estimate fraud probability using the trained Random Forest model.
- Display risk assessment results.
- Includes Quick Demo Mode to load a sample transaction.

### 2. Model Intelligence

- Displays the trained model's performance metrics.
- Provides visual insights into classification performance.
- Helps users understand the model's predictive capabilities.

### 3. Batch Risk Analysis

- Upload transaction datasets in CSV format.
- Automatically validate required columns.
- Process multiple transactions together.
- Calculate fraud probability for each transaction.
- Flag potentially suspicious transactions for review.
- Visualise batch analysis results.
- Download the scored transaction report.

### 4. Sample CSV Template

- Download a ready-to-use CSV template.
- Includes all 30 required input features.
- Makes it easier to understand the expected dataset format.

### 5. Interactive Dashboard

- Modern dark-themed interface.
- Responsive layout.
- Interactive charts and visualisations.
- Easy-to-use transaction input controls.
- Dedicated sections for transaction analysis, model intelligence, and batch risk analysis.

## 🧠 Machine Learning Approach

FraudGuard uses a **Random Forest Classifier** to distinguish between legitimate and potentially fraudulent transactions.

### Dataset

The project uses the Credit Card Fraud Detection dataset from Kaggle.

**Dataset characteristics:**

| Attribute               | Details                  |
| ----------------------- | ------------------------ |
| Original transactions   | 284,807                  |
| Features                | 30 input features        |
| Target variable         | Class                    |
| Legitimate transactions | Class 0                  |
| Fraudulent transactions | Class 1                  |
| Model                   | Random Forest Classifier |

After removing duplicate records, the cleaned dataset contained:

- **283,726** transactions.
- **473** fraudulent transactions.

### Input Features

The model uses 30 input features:

- `Time` – Seconds elapsed between a transaction and the first transaction in the dataset.
- `Amount` – Transaction amount.
- `V1` to `V28` – Anonymised numerical features generated using Principal Component Analysis (PCA).

**Important:** V1–V28 are anonymised transformed features. They do not represent ordinary transaction details that a user can directly obtain from a bank card.

### Model Training

The project follows a machine-learning workflow:

1. Dataset collection and loading.
2. Data cleaning and duplicate removal.
3. Exploratory data analysis.
4. Feature preparation.
5. Handling class imbalance.
6. Training and evaluating machine-learning models.
7. Selecting the Random Forest model.
8. Saving the trained model.
9. Integrating the model into the Streamlit application.

## 📊 Model Performance

The selected Random Forest model achieved the following test-set results:

| Metric            |   Score |
| ----------------- | ------: |
| Accuracy          | 99.938% |
| Precision         |  91.67% |
| Recall            |  69.47% |
| F1-Score          |  79.04% |
| ROC-AUC           |  97.72% |
| Average Precision |  79.48% |

### Understanding the Results

- **Accuracy:** Overall proportion of correctly classified transactions.
- **Precision:** Proportion of predicted fraudulent transactions that were actually fraudulent.
- **Recall:** Proportion of actual fraudulent transactions identified by the model.
- **F1-Score:** Balance between precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes.
- **Average Precision:** Summarises precision-recall performance.

Because credit card fraud datasets are highly imbalanced, accuracy alone is not sufficient to evaluate fraud detection performance. Precision and recall are particularly important.

## 🛠️ Technology Stack

| Technology                | Purpose                             |
| ------------------------- | ----------------------------------- |
| Python                    | Core programming language           |
| Jupyter Notebook          | Data analysis and model development |
| Pandas                    | Data manipulation                   |
| NumPy                     | Numerical computing                 |
| Scikit-learn              | Machine learning                    |
| Imbalanced-learn          | Handling class imbalance            |
| Joblib                    | Model serialization                 |
| Streamlit                 | Interactive web application         |
| Plotly                    | Interactive data visualisation      |
| Matplotlib                | Data visualisation                  |
| Seaborn                   | Statistical visualisation           |
| Git & GitHub              | Version control and project hosting |
| Streamlit Community Cloud | Application deployment              |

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
│
├── README.md
│
└── notebooks/
    └── Model_Training.ipynb
```

*The exact notebook filename or additional files may vary depending on the repository's current contents.*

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

**macOS/Linux:**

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

The application should open in your browser at:

```text
http://localhost:8501
```

## 📥 Batch CSV Input Format

For batch analysis, upload a CSV file containing the following columns:

```text
Time, V1, V2, V3, V4, V5, V6, V7, V8, V9,
V10, V11, V12, V13, V14, V15, V16, V17,
V18, V19, V20, V21, V22, V23, V24, V25,
V26, V27, V28, Amount
```

The `Class` column is not required for prediction.

You can download the sample CSV template directly from the Batch Risk Analysis section of the live application.

## 🔍 How to Use FraudGuard

1. Open the live application.
2. Select **Transaction Analysis** to evaluate an individual sample transaction.
3. Use Quick Demo Mode to load example input values.
4. Explore **Model Intelligence** to review model performance.
5. Open **Batch Risk Analysis** to upload a CSV file.
6. Review the transaction risk probabilities and flagged records.
7. Download the analysis report if required.

## 🎯 Project Objectives

- Apply machine learning to a financial security problem.
- Understand classification techniques for fraud detection.
- Work with highly imbalanced datasets.
- Evaluate models using multiple performance metrics.
- Develop an interactive machine-learning application.
- Demonstrate the integration of data science and web application deployment.

## ⚠️ Limitations and Disclaimer

FraudGuard is an **educational and demonstration project** developed for learning and showcasing machine-learning concepts.

- It is not connected to any real bank or payment gateway.
- It does not process live financial transactions.
- It is not intended for real-world emergency or financial decision-making.
- The anonymised V1–V28 features cannot be directly reconstructed from ordinary credit card information.
- Model predictions are experimental and should not be treated as definitive fraud determinations.
- Flagged transactions require further investigation and human review.

The reported model performance is based on the project's test dataset and does not guarantee equivalent performance on real-world transactions.

## 🔮 Future Improvements

Potential future enhancements include:

- Integration with real-time transaction data.
- Advanced anomaly detection techniques.
- Model explainability using SHAP.
- Improved fraud detection recall.
- Model monitoring and performance tracking.
- Enhanced reporting and analytics.
- API-based model integration.

## 👨‍💻 Author

**Mohammad Bilal Shaikh**

Computer Engineering Student | AI & Machine Learning | Data Analytics

- **GitHub:** [https://github.com/MohammadBilalShaikh9922](https://github.com/MohammadBilalShaikh9922)
- **Portfolio:** [https://mohammad-bilal-portfolio.onrender.com](https://mohammad-bilal-portfolio.onrender.com)
- **LinkedIn:** [https://www.linkedin.com/in/mohammad-bilal-shaikh-2a73b3327/](https://www.linkedin.com/in/mohammad-bilal-shaikh-2a73b3327/)
- **Email:** [bilalshaikh1339@gmail.com](mailto\:bilalshaikh1339@gmail.com)

---

\<p align="center">   ⭐ If you find this project interesting, consider giving it a star! \</p>

\<p align="center">   \*\*FraudGuard — Turning Transaction Data into Risk Intelligence.\*\* \</p>
