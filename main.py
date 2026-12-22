from contextlib import asynccontextmanager
from pathlib import Path
import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Deine bestehenden Funktionen aus dem Starter-Code importieren
from starter.ml.data import process_data
from starter.ml.model import inference

# Speicherort für Modell, Encoder und LabelBinarizer
ml_artifacts = {}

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

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pfade passend zu deinem train_model.py (Ordner "model" im Root)
    model_dir = Path(__file__).resolve().parent / "model"
    try:
        with open(model_dir / "model.pkl", "rb") as f:
            ml_artifacts["model"] = pickle.load(f)
        with open(model_dir / "encoder.pkl", "rb") as f:
            ml_artifacts["encoder"] = pickle.load(f)
        with open(model_dir / "lb.pkl", "rb") as f:
            ml_artifacts["lb"] = pickle.load(f)
        print("Modell, Encoder und LabelBinarizer erfolgreich geladen.")
    except Exception as e:
        print(f"Fehler beim Laden der Modell-Dateien: {e}")
    yield
    ml_artifacts.clear()

app = FastAPI(title="Census Salary Prediction API", lifespan=lifespan)

# Pydantic-Modell für die 14 Features des Census-Datensatzes
# 'alias' sorgt dafür, dass JSON-Keys mit Bindestrich (z. B. "marital-status") akzeptiert werden
class CensusData(BaseModel):
    age: int = Field(..., example=39)
    workclass: str = Field(..., example="State-gov")
    fnlgt: int = Field(..., example=77516)
    education: str = Field(..., example="Bachelors")
    education_num: int = Field(..., alias="education-num", example=13)
    marital_status: str = Field(..., alias="marital-status", example="Never-married")
    occupation: str = Field(..., example="Adm-clerical")
    relationship: str = Field(..., example="Not-in-family")
    race: str = Field(..., example="White")
    sex: str = Field(..., example="Male")
    capital_gain: int = Field(..., alias="capital-gain", example=2174)
    capital_loss: int = Field(..., alias="capital-loss", example=0)
    hours_per_week: int = Field(..., alias="hours-per-week", example=40)
    native_country: str = Field(..., alias="native-country", example="United-States")

    class Config:
        populate_by_name = True

@app.get("/")
def health_check():
    return {
        "message": "Willkommen zur Census Salary Prediction API!",
        "artifacts_loaded": len(ml_artifacts) == 3
    }

@app.post("/predict")
def predict(data: CensusData):
    if len(ml_artifacts) < 3:
        raise HTTPException(status_code=503, detail="Modell-Artefakte nicht vollständig geladen.")

    # 1. Input mit Original-Spaltennamen (inkl. Bindestriche) in einen DataFrame umwandeln
    input_dict = data.model_dump(by_alias=True)
    df = pd.DataFrame([input_dict])

    # 2. Daten mit deiner Funktion & gespeichertem Encoder aufbereiten (label=None, da Prediction)
    X, _, _, _ = process_data(
        df,
        categorical_features=cat_features,
        label=None,
        training=False,
        encoder=ml_artifacts["encoder"],
        lb=ml_artifacts["lb"],
    )

    # 3. Vorhersage berechnen und mit LabelBinarizer wieder in Text ("<=50K" / ">50K") umwandeln
    preds = inference(ml_artifacts["model"], X)
    prediction_label = ml_artifacts["lb"].inverse_transform(preds)[0]

    return {"prediction": str(prediction_label)}
