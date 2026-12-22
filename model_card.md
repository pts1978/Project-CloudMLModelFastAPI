# Model Card

For additional information see the Model Card paper: Mitchell et al., "Model Cards for Model Reporting"


## Model Details
* **Entwickler & Datum:** Truman Sutanto, Dez 2026
* **Modelltyp & Version:** `RandomForestClassifier` (`scikit-learn`, `random_state=42`, Standard-Hyperparameter), v1.0, binäre Klassifikation.
* **Lizenz & Kontakt:** LICENSE.txt, Truman Sutanto

## Intended Use
* **Primärer Zweck:** Binäre Klassifikation auf tabellarischen Daten (Schulung).
* **Zielgruppe:** Data Scientists und Stakeholder zur Bewertung von Modellgüte und Subgruppen-Fairness.
* **Out-of-Scope:** Vollautomatisierte Entscheidungen ohne menschliche Kontrolle sowie Daten mit abweichender Feature-Vorverarbeitung.

## Training Data
* **Datensatz:** Train-Split von census.csv
* **Vorverarbeitung:** One-Hot-Encoding der kategorischen Features in numerische Arrays (`X_train`) und Binarisierung der Zielvariable (`y_train`).

## Evaluation Data
* **Datensatz:** Test-Split von census.csv
* **Nutzung:** Encodierte Daten (`X`) für die Inferenz; unencodierter Original-DataFrame (`df`) zur lesbaren Auswertung einzelner Merkmals-Slices.

## Metrics
* **Metriken (`zero_division=1`):** Precision, Recall und F1-Score (`fbeta_score` mit `beta=1`) – berechnet sowohl global als auch disaggregiert pro Feature-Kategorie (`compute_slice_metrics`).
* **Gesamtergebnis:** Precision: `0.7448` | Recall: `0.6079` | F1-Score: `0.6694`
* **Slice-Ergebnisse:** `./slice_output.txt`

## Ethical Considerations
* **Fairness-Prüfung:** Über `compute_slice_metrics` werden potenzielle Leistungsunterschiede (Bias) bei sensiblen oder relevanten Merkmalen systematisch sichtbar gemacht.
* **Risiko:** Fehlklassifikationen können je nach Einsatzgebiet zu ungleicher Behandlung einzelner Subgruppen führen.

## Caveats and Recommendations
* **Nur unitarische Slices:** Aktuell werden Features einzeln ausgewertet; für eine tiefere Fairness-Analyse sollten zusätzlich Merkmalskombinationen (*intersectional results*) geprüft werden.
* **Kleine Stichproben & `zero_division=1`:** Slices mit kleinem `sample_count` sind statistisch unsicher, und `zero_division=1` kann Metriken bei fehlenden positiven Fällen künstlich auf `1.0` setzen.
* **Empfehlung:** Vor dem Produktiveinsatz Schwellenwerte (Thresholds) prüfen und schwach performende Slices gezielt nachschärfen.
