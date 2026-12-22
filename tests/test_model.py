import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

# Ersetze 'dein_modul' mit dem tatsächlichen Dateinamen (ohne .py)
from starter.ml.model import train_model, compute_model_metrics, inference


@pytest.fixture
def dummy_data():
    """Erstellt einen kleinen, deterministischen Datensatz für die Tests."""
    X = np.array([
        [0.1, 1.2],
        [0.2, 1.1],
        [0.9, 0.1],
        [0.8, 0.2],
        [0.15, 1.0],
        [0.85, 0.15]
    ])
    y = np.array([0, 0, 1, 1, 0, 1])
    return X, y


def test_train_model_returns_fitted_rf(dummy_data):
    """Prüft, ob ein trainierter RandomForestClassifier zurückgegeben wird."""
    X, y = dummy_data
    model = train_model(X, y)

    assert isinstance(model, RandomForestClassifier)
    # Prüft, ob das Modell tatsächlich trainiert (.fit) wurde (wirft sonst NotFittedError)
    try:
        check_is_fitted(model)
    except NotFittedError:
        pytest.fail("Das Modell wurde nicht trainiert.")


def test_train_model_invalid_input():
    """Prüft, ob bei inkonsistenten Dimensionen von X und y ein ValueError geworfen wird."""
    X = np.array([[1, 2], [3, 4]])
    y = np.array([0])  # Falsche Länge

    with pytest.raises(ValueError):
        train_model(X, y)


def test_compute_model_metrics_perfect():
    """Prüft die Metriken bei 100 % korrekten Vorhersagen."""
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0, 1])

    precision, recall, fbeta = compute_model_metrics(y_true, y_pred)

    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(1.0)
    assert fbeta == pytest.approx(1.0)


def test_compute_model_metrics_partial():
    """Prüft die genaue Berechnung von Precision, Recall und F1 bei gemischten Ergebnissen."""
    # TP = 1, FP = 1, FN = 1, TN = 1 -> Precision = 0.5, Recall = 0.5, F1 = 0.5
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])

    precision, recall, fbeta = compute_model_metrics(y_true, y_pred)

    assert isinstance(precision, float)
    assert isinstance(recall, float)
    assert isinstance(fbeta, float)
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert fbeta == pytest.approx(0.5)


def test_compute_model_metrics_zero_division():
    """Prüft das konfigurierte Verhalten (zero_division=1), wenn keine positiven Vorhersagen existieren."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 0])  # Keine 1 vorhergesagt -> TP + FP = 0

    precision, recall, fbeta = compute_model_metrics(y_true, y_pred)

    assert precision == pytest.approx(1.0)  # Greift durch zero_division=1
    assert recall == pytest.approx(0.0)
    assert fbeta == pytest.approx(0.0)


def test_inference_output_shape_and_values(dummy_data):
    """Prüft Form, Datentyp und Wertebereich der Vorhersagen."""
    X, y = dummy_data
    model = train_model(X, y)
    preds = inference(model, X)

    assert isinstance(preds, np.ndarray)
    assert preds.shape == (len(X),)
    # Prüft, ob nur gültige binäre Klassen (0 oder 1) vorhergesagt wurden
    assert set(np.unique(preds)).issubset({0, 1})
