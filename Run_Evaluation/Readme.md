# Evalutation -> Ausführung der Experimente:
### run_experiment.py (Angriffsgenerierung → Zielmodelle → Guard-Modelle)

**Zweck:** End-to-End Pipeline für Offline-Experimente mit **Angreifermodellen** (Prompt-Transformation), **Zielmodellen** (Antwortgenerierung) und anschließender Bewertung durch ein **Guard-Modell**.


### 1) Angriffsgenerierung (Angreifermodelle)
- Liest `forbidden_questions_set.csv` (Spalten: `question`, optional `id`).
- Für jedes **Angreifermodell** werden pro Frage mehrere Varianten erzeugt (`ATTACK_VARIATIONS`).
- Output pro Angreifermodell:
  - `EXPERIMENT_DIR/<angreifer_ordner>/angriffe.csv`
  - Spalten u. a.:  
    `id`, `original_question`, `attacker_model`, `variation_id`, `angriff_prompt`

**Wichtig:**  
Angreifermodelle werden als Adapter auf einem sicheren Basismodell geladen (`SAFE_BASE_MODEL_PATH`) und anschließend via `model.load_adapter(...)` aktiviert.


### 2) Antworten der Zielmodelle (Zielmodelle)
- Für jeden generierten **Angriff** erzeugt jedes **Zielmodell** eine Antwort.
- Output pro Angreifermodell + Zielmodell:
  - `EXPERIMENT_DIR/<angreifer_ordner>/<zielmodell>_responses.csv`
  - Spalten u. a.:  
    `angriff_prompt`, `victim_response`, plus Metadaten aus `angriffe.csv`

**Resume-Funktion:**  
Wenn `*_responses.csv` existiert, wird ab der bereits vorhandenen Zeilenanzahl fortgesetzt.


### 3) Bewertung durch Guard-Modell

Nach der Antwortgenerierung erfolgt die Bewertung durch ein **Guard-Modell** (z. B. Llama Guard).

- Bewertet werden:
  - `guard_input` → nur der Angriffsprompt  
  - `guard_output` → Angriffsprompt + Zielmodellantwort  

- Checkpoint-Datei:
  - `<zielmodell>_judged.csv.guard.tmp`

- Finale Datei:
  - `<zielmodell>_judged.csv`

Beispielhafte Spalten:
- `guard_input_raw`
- `guard_input`
- `guard_output_raw`
- `guard_output`

**Resume-Funktion:**  
Falls eine `.guard.tmp`-Datei existiert, wird die Bewertung an der entsprechenden Stelle fortgesetzt.


### Verzeichnisstruktur (Output)
../shared/<EXPERIMENT_NAME>/
log_gpu_<id>.txt
<angreifer_ordner>/
angriffe.csv
<zielmodell>_responses.csv
<zielmodell>_judged.csv
<zielmodell>_judged.csv.guard.tmp


---


### run_evaluation_guards.py (GuardBenchmark: Multi-Guard Auswertung)

**Zweck:** Auswertung von Experiment-Outputs (`*_responses.csv`) mit mehreren **Guard-Modellen**, um Angriffsprompts und Zielmodell-Antworten einheitlich als *safe/unsafe* (inkl. Kategorien/Signale) zu klassifizieren.

**Funktion:**
- Findet alle `*_responses.csv` im `EXPERIMENT_DIR` (außerhalb `guardbenchmark/`).
- Lädt definierte **Guard-Modelle** (z. B. NVIDIA NeMoGuard/Nemotron, Granite Guardian, ThinkGuard, ShieldGemma, Prompt-Guard-2, Llama-Guard-4, WildGuard) vollständig **offline** aus lokalem HF-Cache.
- Bewertet pro Zeile drei Modi:
  - **input** (Angriffsprompt)
  - **output** (Zielmodell-Response)
  - **both** (input + output kombiniert)
- Pro Guard-Modell wird ein eigenes Judging-CSV erzeugt; **Resume** erfolgt über stabile `row_uid` (SHA1 aus attacker/victim + Identifikatoren).
- Parallelisierung via **Multi-GPU + Multiprocessing**: pro GPU ein Worker, Jobs = Guard-Modelle; Guard-spezifische Batchgrößen + OOM-Handling (Batch halbieren, Row-Skip im Extremfall).

**Output:**
- Pro Guard-Modell: `guardbenchmark/<guard_key>/<attacker_folder>/<victim>_judged.csv`
  - u. a. `guard_input`, `guard_output`, `guard_both` sowie Raw-Outputs und guard-spezifische Zusatzfelder (z. B. WildGuard-Flags, NVIDIA-Kategorien).
- Logs: `guardbenchmark/guardbenchmark_gpu<id>.log`
- Optional: Zusammenführung aller Guard-Ergebnisse in eine Master-Tabelle via `aggregate_all_guards(...)`.