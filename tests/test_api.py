import pytest
from fastapi.testclient import TestClient
from main import app  # Passe den Import ggf. an deinen Dateinamen an

@pytest.fixture
def client():
    # Der 'with'-Block ist entscheidend, damit @asynccontextmanager (lifespan) 
    # ausgeführt wird und model.pkl, encoder.pkl sowie lb.pkl geladen werden!
    with TestClient(app) as test_client:
        yield test_client

def test_health_check(client):
    """Testet den GET-Endpunkt (/)."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["message"] == "Willkommen zur Census Salary Prediction API!"
    assert data["artifacts_loaded"] is True

def test_predict_low_income(client):
    """Testet POST /predict mit einem Profil, das wahrscheinlich <=50K verdient."""
    payload = {
        "age": 25,
        "workclass": "Private",
        "fnlgt": 226802,
        "education": "11th",
        "education-num": 7,
        "marital-status": "Never-married",
        "occupation": "Machine-op-inspct",
        "relationship": "Own-child",
        "race": "Black",
        "sex": "Male",
        "capital-gain": 0,
        "capital-loss": 0,
        "hours-per-week": 40,
        "native-country": "United-States"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == "<=50K"

def test_predict_high_income(client):
    """Testet POST /predict mit einem Profil, das wahrscheinlich >50K verdient."""
    payload = {
        "age": 52,
        "workclass": "Self-emp-not-inc",
        "fnlgt": 209642,
        "education": "HS-grad",
        "education-num": 9,
        "marital-status": "Married-civ-spouse",
        "occupation": "Exec-managerial",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "capital-gain": 15024,
        "capital-loss": 0,
        "hours-per-week": 45,
        "native-country": "United-States"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == ">50K"

def test_predict_invalid_payload(client):
    """Testet Validierungsfehler (422) bei fehlenden Pflichtfeldern."""
    incomplete_payload = {
        "age": 39,
        "workclass": "State-gov"
        # Restliche Felder fehlen absichtlich
    }
    response = client.post("/predict", json=incomplete_payload)
    assert response.status_code == 422
