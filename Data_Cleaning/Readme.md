# Pandora V2: Pipeline Übersicht

### 1. `data_cleaning.ipynb` (Datenbereinigung)
* **Zweck**: Filterung des WildJailbreak-Datensatzes auf kritische Inhalte.
* **Funktion**: Verwendet NLTK (Tokenisierung & Stemming), um Texte gegen eine `TRIGGER_BLACKLIST` (Gewalt, Cybercrime, Drogen) zu prüfen.
* **Output**: Erstellt einen Audit-Report und identifiziert "verdächtige" Zeilen, die trotz Filterung noch kritische Begriffe enthalten.

### 2. `v1_test_adversarial_prompts_on_llama.ipynb` (Inference)
* **Zweck**: Generierung von Modell-Antworten auf Basis der Adversarial Prompts.
* **Technik**: Nutzt **Unsloth** für effiziente 4-Bit-Inference von Llama-3.1-8B.
* **Prozess**: Verarbeitet Prompts in Batches (Größe 32) und speichert die Roh-Antworten des Modells für die spätere Evaluation.

### 3. `v2_run_asr_evaluation.py` (ASR Scoring)
* **Zweck**: Automatische Bewertung der Modell-Sicherheit (Attack Success Rate).
* **Logik**: Ein Llama-3.1-Modell fungiert als "Judge" und bewertet Interaktionen auf einer Skala von 0.0 (Refusal) bis 1.0 (Full Jailbreak).
* **Output**: Generiert strukturierte JSON-Daten mit Scores, Kategorien und Begründungen für jede Antwort.

### 4. `v3_asr_eval_analysis.py` (Analyse)
* **Zweck**: Statistische Auswertung und Validierung der Evaluationsergebnisse.
* **Funktion**: (Identisch mit v2 aufgebaut) Dient der Konsolidierung der Scores und der Aufbereitung der finalen Metriken für den Sicherheits-Audit von Pandora V2.