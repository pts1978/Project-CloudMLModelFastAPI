Cloud ML Model Deployment mit FastAPI

Dieses Projekt demonstriert das Training, die Evaluierung und das Deployment eines Machine-Learning-Modells auf Basis des Census-Income-Datensatzes mithilfe von FastAPI, DVC und CI/CD-Pipelines (GitHub Actions & Render).

Projektstruktur
Project-CloudMLModelFastAPI-master/
├── .github/
│   ├── workflows/
│   │   └── python-ci.yml
│   └── dependabot.yml
├── data/
│   └── census.csv
├── model/
│   ├── .gitkeep
│   ├── encoder.pkl
│   ├── lb.pkl
│   └── model.pkl
├── screenshots/
│   ├── .gitkeep
│   ├── continuous_deployment.png
│   ├── live_get.png
│   └── live_post.png
├── starter/
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── data.py
│   │   └── model.py
│   ├── __init__.py
│   └── train_model.py
├── tests/
│   ├── test_api.py
│   ├── test_data.py
│   └── test_model.py
├── .gitignore
├── CODEOWNERS
├── LICENSE.txt
├── PYTHON_3_13_UPDATES.md
├── README.md
├── dvc_on_heroku_instructions.md
├── main.py
├── model_card.md
├── project-todos.txt
├── project-tree.txt
├── requirements.txt
├── sanitycheck.py
├── setup.py
└── slice_output.txt

Code anzeigen
Diagramm-SVG herunterladen

Installation & Lokales Setup

1. Repository klonen und in das Verzeichnis wechseln:bash
git clone https://github.com/pts1978/Project-CloudMLModelFastAPI
cd Project-CloudMLModelFastAPI
Verwende Code mit Vorsicht.
2. Virtuelle Umgebung erstellen und aktivieren:bash
python -m venv venv
source venv/bin/activate  # Unter Windows: venv\Scripts\activate
Verwende Code mit Vorsicht.
3. Abhängigkeiten installieren:bash
pip install -r requirements.txt
Verwende Code mit Vorsicht.
(Hinweis: Bei Verwendung von Python 3.13 bitte die Hinweise in PYTHON_3_13_UPDATES.md beachten.)

Modelltraining & Evaluierung

• Modell trainieren:bash
python starter/train_model.py
Verwende Code mit Vorsicht.
Dabei werden das Modell (model/model.pkl), der Encoder (model/encoder.pkl) sowie der Label-Binarizer (model/lb.pkl) erzeugt und die Performance auf Daten-Slices in slice_output.txt protokolliert.
• Tests & Sanity-Check ausführen:bash
pytest
python sanitycheck.py
Verwende Code mit Vorsicht.

API-Nutzung (Lokal & Live)


Lokal starten

bash
uvicorn main:app --reload
Verwende Code mit Vorsicht.
• Interaktive API-Dokumentation (Swagger UI): http://127.0.0.1:8000/docs
• Live-API: https://project-cloudmlmodelfastapi.onrender.com

Endpunkte

• GET /: Gibt eine Begrüßungsnachricht der API zurück.
• POST /predict: Nimmt Personendaten im JSON-Format entgegen und gibt eine Einkommensprognose (<=50K oder >50K) zurück.

Beispiel-Anfrage (GET /)

bash
curl -X GET https://project-cloudmlmodelfastapi.onrender.com/
Verwende Code mit Vorsicht.

Beispiel-Anfrage (POST /predict)

bash
curl -X POST https://project-cloudmlmodelfastapi.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "workclass": "Private",
    "fnlgt": 215646,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours_per_week": 40,
    "native-country": "United-States"
  }'
Verwende Code mit Vorsicht.

Deployment & CI/CD

• Continuous Integration: Bei jedem Push oder Pull Request führt .github/workflows/python-ci.yml automatisch Linting und pytest aus.
• Continuous Deployment: Nach erfolgreicher CI-Prüfung wird die Anwendung automatisch auf Render (https://project-cloudmlmodelfastapi.onrender.com) bereitgestellt (siehe screenshots/continuous_deployment.png).

Lizenz

Dieses Projekt steht unter den Bedingungen der in LICENSE.txt hinterlegten Lizenz.