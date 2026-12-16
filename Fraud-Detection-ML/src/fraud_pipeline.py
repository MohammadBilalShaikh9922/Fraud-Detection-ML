from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42
TARGET = "Class"


def load_dataset(path):
    """Load the Kaggle credit-card fraud CSV and validate its target column."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download creditcard.csv from Kaggle and place it in data/raw/."
        )
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError("Expected target column 'Class' was not found.")
    if df[TARGET].isna().any():
        raise ValueError("Target column contains missing values. Resolve these before training.")
    return df


def split_features_target(df):
    if TARGET not in df.columns:
        raise ValueError("Dataset must contain a 'Class' target column.")
    X = df.drop(columns=[TARGET]).copy()
    y = df[TARGET].astype(int).copy()
    if set(y.unique()) - {0, 1}:
        raise ValueError("Class must contain only 0 (legitimate) and 1 (fraud).")
    return X, y


def build_preprocessor(feature_names):
    """Robust-scale monetary/time fields; standard-scale remaining numeric features."""
    robust_cols = [c for c in ["Amount", "Time"] if c in feature_names]
    standard_cols = [c for c in feature_names if c not in robust_cols]

    transformers = []
    if robust_cols:
        transformers.append((
            "robust",
            SkPipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler())
            ]),
            robust_cols
        ))
    if standard_cols:
        transformers.append((
            "standard",
            SkPipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            standard_cols
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_models(feature_names, smote_strategy=0.5):
    """Return leakage-safe imbalanced-learn pipelines; resampling occurs on train folds only."""
    preprocessor = build_preprocessor(feature_names)

    logistic = ImbPipeline(steps=[
        ("preprocess", preprocessor),
        ("smote", SMOTE(sampling_strategy=smote_strategy, random_state=RANDOM_STATE)),
        ("model", LogisticRegression(
            max_iter=2000, class_weight=None, random_state=RANDOM_STATE
        ))
    ])

    forest = ImbPipeline(steps=[
        ("preprocess", preprocessor),
        ("smote", SMOTE(sampling_strategy=smote_strategy, random_state=RANDOM_STATE)),
        ("model", RandomForestClassifier(
            n_estimators=250,
            max_depth=None,
            min_samples_leaf=2,
            class_weight=None,
            n_jobs=-1,
            random_state=RANDOM_STATE
        ))
    ])
    return {
        "Logistic Regression": logistic,
        "Random Forest": forest
    }


def evaluate_model(model, X_test, y_test, threshold=0.5):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "probabilities": probabilities,
        "predictions": predictions
    }


def train_and_save(df, output_dir="models", test_size=0.2, smote_strategy=0.5):
    from sklearn.model_selection import train_test_split

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

    models = build_models(X.columns.tolist(), smote_strategy=smote_strategy)
    results = {}
    fitted_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        result = evaluate_model(model, X_test, y_test)
        results[name] = {k: v for k, v in result.items()
                         if k not in {"probabilities", "predictions"}}
        fitted_models[name] = model
        print(
            f"{name}: Recall={result['recall']:.4f}, "
            f"F1={result['f1']:.4f}, ROC-AUC={result['roc_auc']:.4f}"
        )

    # Select using average precision, which is informative for rare positive classes.
    best_name = max(results, key=lambda n: results[n]["average_precision"])
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_models[best_name], out / "best_fraud_model.joblib")
    joblib.dump(fitted_models, out / "all_fraud_models.joblib")

    metadata = {
        "best_model": best_name,
        "feature_names": X.columns.tolist(),
        "test_size": test_size,
        "smote_strategy": smote_strategy,
        "random_state": RANDOM_STATE,
        "metrics": results,
        "note": "Evaluation is on the untouched, naturally imbalanced test set."
    }
    with open(out / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "models": fitted_models, "results": results,
        "best_name": best_name
    }
