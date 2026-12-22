from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score


def train_model(X_train: np.ndarray, y_train: np.ndarray):
    """
    Trains a machine learning model and returns it.

    Inputs
    ------
    X_train : np.ndarray
        Training data.
    y_train : np.ndarray
        Labels.
    Returns
    -------
    model
        Trained machine learning model.
    """
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y: np.ndarray, preds: np.ndarray):
    """
    Validates the trained machine learning model using precision, recall, F1.

    Inputs
    ------
    y : np.ndarray
        Known labels, binarized.
    preds : np.ndarray
        Predicted labels, binarized.
    Returns
    -------
    precision : float
    recall : float
    fbeta : float
    """
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    return precision, recall, fbeta


def inference(model, X: np.ndarray) -> np.ndarray:
    """Run model inferences and return the predictions.

    Inputs
    ------
    model : sklearn classifier
        Trained machine learning model.
    X : np.ndarray
        Data used for prediction.
    Returns
    -------
    preds : np.ndarray
        Predictions from the model.
    """
    return model.predict(X)


def compute_slice_metrics(
    df: pd.DataFrame,
    categorical_features: list[str],
    y_true: np.ndarray,
    preds: np.ndarray,
) -> dict:
    """
    Computes precision, recall, and F1 score on slices of categorical features.

    Inputs
    ------
    df : pd.DataFrame
        Test dataframe containing the original categorical columns.
    categorical_features : list[str]
        List of categorical feature column names.
    y_true : np.ndarray
        True binarized labels.
    preds : np.ndarray
        Predicted binarized labels.
    Returns
    -------
    slice_metrics : dict
        Nested dictionary mapping feature -> category -> metrics dict.
    """
    slice_metrics = {}
    for feature in categorical_features:
        slice_metrics[feature] = {}
        for category in df[feature].unique():
            mask = (df[feature] == category).to_numpy()
            y_slice = y_true[mask]
            preds_slice = preds[mask]

            precision, recall, f1 = compute_model_metrics(
                y_slice, preds_slice
            )
            slice_metrics[feature][category] = {
                "sample_count": int(mask.sum()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
    return slice_metrics


def save_slice_metrics(slice_metrics: dict, output_path: Path) -> None:
    """
    Writes computed slice metrics to a text file.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        for feature, categories in slice_metrics.items():
            f.write(f"=== Feature: {feature} ===\n")
            for category, metrics in categories.items():
                f.write(
                    f"  {category} (n={metrics['sample_count']}): "
                    f"Precision={metrics['precision']:.4f}, "
                    f"Recall={metrics['recall']:.4f}, "
                    f"F1={metrics['f1']:.4f}\n"
                )
            f.write("\n")


def save_artifacts(model, encoder, lb, model_dir: Path) -> None:
    """
    Saves the trained model, encoder, and label binarizer as pickle files.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(model_dir / "encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)
    with open(model_dir / "lb.pkl", "wb") as f:
        pickle.dump(lb, f)
