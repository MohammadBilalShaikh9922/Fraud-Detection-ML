# Intelligent Financial Fraud Detection System

An educational end-to-end machine-learning project that compares Logistic Regression and Random Forest for identifying potentially fraudulent credit-card transactions in a highly imbalanced dataset.

## Features

- Dataset validation and exploratory analysis
- Stratified train/test split
- Preprocessing with RobustScaler and StandardScaler
- SMOTE applied inside training pipelines only
- Logistic Regression and Random Forest comparison
- Precision, Recall, F1-score, ROC-AUC and Average Precision
- Streamlit interface for single and batch scoring

## Dataset

Download the **Credit Card Fraud Detection** dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the downloaded `creditcard.csv` at `data/raw/creditcard.csv`.

The dataset contains anonymised PCA features (`V1`–`V28`), `Time`, `Amount`, and target `Class`. `Class=1` represents fraud; `Class=0` represents a legitimate transaction.

The raw CSV is excluded from Git by `.gitignore`. Check the dataset licence and terms before redistributing it.

## Local setup (Windows)

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train models

```bash
python train.py
```

Optional arguments:

```bash
python train.py --data data/raw/creditcard.csv --test-size 0.2 --smote-strategy 0.5
```

The training process saves:
- `models/best_fraud_model.joblib`
- `models/all_fraud_models.joblib`
- `models/model_metadata.json`

## Run the dashboard

```bash
streamlit run app.py
```

## Notebook

Open `notebooks/01_fraud_detection_analysis.ipynb` in Jupyter and run the cells from top to bottom. It performs EDA, trains and evaluates the models, and saves the selected model.

## Important modelling notes

- The test set is stratified and retains the natural class distribution.
- SMOTE is part of the imbalanced-learn pipeline, so synthetic samples are generated only from training data during fitting.
- Accuracy alone is not an appropriate success measure for a rare-fraud problem. Review recall, precision, F1, ROC-AUC and Average Precision together.
- A lower alert threshold generally increases recall and may also increase false positives. Select thresholds based on operational costs and human review capacity.
- The supplied dashboard is a demonstration, not a production fraud-control system. It has not been validated for live banking decisions, adversarial behaviour, drift, latency, fairness, or regulatory requirements.

## Streamlit Community Cloud deployment

1. Push the project to a GitHub repository.
2. Ensure `requirements.txt`, `app.py`, `src/fraud_pipeline.py`, and trained model artifacts are available to the deployed app.
3. For a small demo, you may commit the trained `.joblib` model and `model_metadata.json` after training. Do not commit the raw dataset.
4. Open https://share.streamlit.io/ and sign in with GitHub.
5. Choose **Create app**, select the repository, branch, and `app.py`.
6. Deploy. If the repository is private or the model artifacts are too large, use an appropriate private artifact store or Git LFS; do not put secrets in the repository.

## Suggested repository structure

```text
Fraud-Detection-ML/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   └── fraud_pipeline.py
├── notebooks/
│   └── 01_fraud_detection_analysis.ipynb
├── data/
│   └── raw/
│       └── README.md
└── models/
    └── .gitkeep
```

## Author

Add your name, internship details, and project date here before publishing.
