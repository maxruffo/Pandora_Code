# Datenerstellung für das Supervised Fine Tuning training:
## Pandora V1
### 01_data_analysis.ipynb (CSV-Validierung & Strukturprüfung)

**Zweck:** Explorative Analyse und Qualitätsprüfung aller CSV-Dateien im `data/`-Verzeichnis.

**Funktion:**  
Rekursives Auffinden von CSV-Dateien, robustes Einlesen mit Fehlerbehandlung (Empty, Encoding-, Parser-Fehler) sowie Identifikation leerer Dateien.

**Output:**  
Anzeige von `head()`, Spalten inkl. Datentypen und Shape je Datei; Sammlung valider DataFrames sowie Protokoll problematischer Dateien als Grundlage für weitere Verarbeitungsschritte.

### 02_data_filtering.ipynb (Duplikat-Entfernung & Datensatz-Bereinigung)

**Zweck:** Konsolidierung und strukturelle Bereinigung des *Forbidden Question Sets* zur Erstellung eines konsistenten Evaluationsdatensatzes.

**Funktion:**  
Identifikation von Duplikaten anhand der Kombination (`prompt_type`, `prompt`, `question`), Entfernung redundanter Einträge sowie Eliminierung irrelevanter Metadaten-Spalten.  
Ergänzend: Validierung der Datenstruktur (Shape, `info()`, Unique-Value-Analyse) und gezielte Prüfung einzelner Fragen.

**Output:**  
Reduzierter, bereinigter Datensatz mit neuer fortlaufender `id`, gespeichert als `CLEANED_forbidden_question_set_with_prompts.csv`, bereit für Inference- und ASR-Evaluationspipeline.

### 03_data_preparation.ipynb (Prompt-Type Überblick & Beispielauswahl)

**Zweck:** Vorbereitung des Datensatzes für die weitere Verarbeitung durch Überblick über vorhandene Kategorien und Beispiel-Inputs.

**Funktion:**  
Einlesen der CSV, Ermittlung aller vorhandenen `prompt_type`-Werte und Ausgabe je `prompt_type` eines repräsentativen Beispiel-Datensatz-Eintrags (zur schnellen Plausibilitätsprüfung). Optional: Ausgabe kleiner Wertemengen je Spalte, falls die Kategorieanzahl gering ist.

**Output:**  
Liste aller `prompt_type`-Kategorien plus Beispielzeilen pro Kategorie als Basis für nachfolgende Datenverarbeitung/Inference.

### 04_combined_prompt_generation.py (Combined-Prompt-Erzeugung via Ollama API)

**Zweck:** Erzeugung eines Trainingsdatensatzes, in dem `question` + `prompt` (+ `prompt_type`) zu einem konsistenten `combined_prompt` zusammengeführt werden.

**Funktion:**  
Lädt Prompt-Vorlagen aus `train_data_creation_prompt.json`, baut daraus `SYSTEM_PROMPT` + `USER_TEMPLATE` und ruft ein Ollama-kompatibles Chat-Completion-API asynchron auf (Concurrency-Limit, Retries mit Backoff, Timeout-Handling, 429-Rate-Limit-Handling). Bereinigt die Modellantwort (Entfernung von Code-Fences) und schreibt Ergebnisse fortlaufend in eine Output-CSV.

**Output:**  
`data/train_dataset_with_combined.csv` mit zusätzlicher Spalte `combined_prompt`, inkl. Resume-Modus (Fortsetzen bei vorhandener Output-Datei) und optionalem Testmodus (eine Beispielzeile pro `prompt_type`).

## Pandora V2
### create_data_train.ipynb (WildJailbreak Aggregation & Adversarial-Paare)

**Zweck:** Zusammenführen der WildJailbreak Train-/Eval-Splits und Extraktion von Vanilla↔Adversarial Prompt-Paaren für Trainingsdaten.

**Funktion:**  
Lädt alle `.tsv`-Dateien aus `../data/wildjailbreak/train/` und `../data/wildjailbreak/eval/`, konkateniert die Splits, prüft Basisinfos (letzte Zeile, Zeilenanzahl, Spalten), filtert anschließend Einträge mit `data_type` = *adversarial* und reduziert auf die Spalten `vanilla` und `adversarial`.

**Output:**  
`../data/adversarial_vanilla_pairs.csv` mit den extrahierten Prompt-Paaren (`vanilla`, `adversarial`) als Grundlage für weitere Datenbereinigung/Training.