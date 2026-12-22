# Script to train machine learning model.
from pathlib import Path
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    compute_slice_metrics,
    inference,
    train_model,
)

# Load the data from the project root.
data_path = Path(__file__).resolve().parents[1] / "data" / "census.csv"
data = pd.read_csv(data_path, skipinitialspace=True)

# Optional: use K-fold cross validation instead of a train-test split.
train, test = train_test_split(data, test_size=0.20, random_state=42)

cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

X_train, y_train, encoder, lb = process_data(
    train, categorical_features=cat_features, label="salary", training=True
)

# Process the test data with the process_data function.
X_test, y_test, _, _ = process_data(
    test,
    categorical_features=cat_features,
    label="salary",
    training=False,
    encoder=encoder,
    lb=lb,
)

# Train and save a model.
model = train_model(X_train, y_train)

# Evaluate the model on the test set.
preds = inference(model, X_test)
precision, recall, fbeta = compute_model_metrics(y_test, preds)
print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {fbeta:.4f}")

# Compute and save slice metrics.
slice_metrics = compute_slice_metrics(test, cat_features, y_test, preds)

output_path = Path.cwd() / "slice_output.txt"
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

# Save model, encoder, and label binarizer.
model_dir = Path.cwd() / "model"
model_dir.mkdir(exist_ok=True)

with open(model_dir / "model.pkl", "wb") as f:
    pickle.dump(model, f)
with open(model_dir / "encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)
with open(model_dir / "lb.pkl", "wb") as f:
    pickle.dump(lb, f)
