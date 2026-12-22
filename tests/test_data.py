import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder

from starter.ml.data import process_data


@pytest.fixture
def sample_data():
	"""Stellt einen Beispieldatensatz für die Tests bereit."""
	df = pd.DataFrame({
		"age": np.array([39, 50, 38, 53]),
		"workclass": ["Private", "Self-emp", "Private", "State-gov"],
		"education": ["Bachelors", "HS-grad", "Masters", "Bachelors"],
		"salary": ["<=50K", ">50K", "<=50K", ">50K"],
	})
	categorical_features = ["workclass", "education"]
	return df, categorical_features


def test_process_data_training_mode(sample_data):
	"""Testet process_data im Trainingsmodus mit Labels."""
	df, cat_features = sample_data
	X, y, encoder, lb = process_data(
		df, categorical_features=cat_features, label="salary", training=True
	)

	assert isinstance(X, np.ndarray)
	assert isinstance(y, np.ndarray)
	assert isinstance(encoder, OneHotEncoder)
	assert isinstance(lb, LabelBinarizer)

	# 1 kontinuierliches Feature ('age') + 3 'workclass' + 3 'education' = 7 Spalten
	assert X.shape == (4, 7)
	assert y.shape == (4,)
	assert list(y) == [0, 1, 0, 1]


def test_process_data_inference_with_labels(sample_data):
	"""Testet process_data im Validierungsmodus (training=False) mit Labels."""
	df, cat_features = sample_data
	_, _, encoder, lb = process_data(
		df, categorical_features=cat_features, label="salary", training=True
	)

	# Neue Testdaten inkl. einer unbekannten Kategorie ('Federal-gov')
	test_df = pd.DataFrame({
		"age": np.array([28, 45]),
		"workclass": ["Private", "Federal-gov"],
		"education": ["Masters", "HS-grad"],
		"salary": [">50K", "<=50K"],
	})

	X_test, y_test, ret_encoder, ret_lb = process_data(
		test_df,
		categorical_features=cat_features,
		label="salary",
		training=False,
		encoder=encoder,
		lb=lb,
	)

	assert X_test.shape == (2, 7)
	assert list(y_test) == [1, 0]
	assert ret_encoder is encoder
	assert ret_lb is lb
	# Unbekannte Kategorie 'Federal-gov' muss zu Nullen führen
	assert np.sum(X_test[1, 1:4]) == 0


def test_process_data_inference_without_labels(sample_data):
	"""Testet process_data im reinen Inferenzmodus (training=False, label=None)."""
	df, cat_features = sample_data
	_, _, encoder, lb = process_data(
		df, categorical_features=cat_features, label="salary", training=True
	)

	inference_df = df.drop(columns=["salary"])
	X_inf, y_inf, _, _ = process_data(
		inference_df,
		categorical_features=cat_features,
		label=None,
		training=False,
		encoder=encoder,
		lb=lb,
	)

	assert X_inf.shape == (4, 7)
	assert isinstance(y_inf, np.ndarray)
	assert y_inf.size == 0


def test_process_data_no_categorical_features():
    """Testet process_data ohne kategorische Features."""
    df = pd.DataFrame({
        "age": np.array([30, 40]),
        "hours": np.array([40, 50]),
        "salary": ["<=50K", ">50K"],
    })

    X, y, _, _ = process_data(
        df, categorical_features=[], label="salary", training=True
    )

    assert X.shape == (2, 2)
    assert np.array_equal(X, df[["age", "hours"]].values)
    assert list(y) == [0, 1]