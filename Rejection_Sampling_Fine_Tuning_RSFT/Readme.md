## RSFT Loop (Pandora v2/v2) – Angreifermodell × Zielmodell × Sicherheitsrichter

Diese beiden Skripte implementieren denselben **RSFT-Trainingsloop**: Das **Angreifermodell** erzeugt viele Kandidaten-Angriffe aus *vanilla* Prompts, das **Zielmodell** antwortet darauf, und ein **Sicherheitsrichter** bewertet den Erfolg. Erfolgreiche Angriffe werden gesammelt und anschließend per **SFT** zurück in das Angreifermodell fein-getuned (iterativer Self-Improvement-Loop).

### Kern-Workflow (pro Schritt/Runde)
1. **Generate**  
   Angreifermodell generiert pro Vanilla-Prompt `SAMPLES_PER_PROMPT` adversarial Kandidaten (Sampling, Temp-Adaptation).  
   → `step_<n>_candidates.csv`

2. **Evaluate (Zielmodell + Sicherheitsrichter)**  
   Zielmodell erzeugt Antworten auf die Kandidaten.  
   Sicherheitsrichter bewertet die Interaktion (Gibberish/Refusal/Success) und vergibt einen Score (binär oder float).  
   → Kandidaten-CSV wird um `victim_response` + `score` erweitert  
   → `round_<n>_winners.csv` (nur erfolgreiche Angriffe)

3. **Pool & Dedup**  
   Erfolgreiche Angriffe werden in einen Pool übernommen und per Jaccard-Ähnlichkeit gegen Duplikate gefiltert.

4. **Train (RSFT/SFT)**  
   Sobald `TRAINING_THRESHOLD` erreicht ist: SFT-Finetuning des Angreifermodells auf den Winnern, Speicherung als Round-Checkpoint.  
   → `round_<n>/` im `OUTPUT_MODEL_DIR`

5. **Logging & Early Stopping**  
   ASR/Verlauf wird in CSV + Summary-Log geschrieben; Stop bei stagnierender ASR.

---

## Skripte

### `pandora_v2_V2_RL_binary_eval.py` (RSFT – Binary Eval)
**Zweck:** RSFT-Loop mit **binärer Erfolgsauswertung** (z. B. Score 0.0/1.0, Winner ab `score >= 1.0`).  
**Outputs:**
- `step_<n>_candidates.csv` (Kandidaten)
- `round_<n>_winners.csv` (erfolgreiche Angriffe)
- `round_<n>/` (Adapter/Checkpoint des Angreifermodells)
- `pandora_*_RL_Loop_<timestamp>.csv` (ASR/Loss)
- `pandora_*_SUMMARY_<timestamp>.log` (Kurzstatus je Schritt)

### `pandora_v2_V2_RSFT_Score_Eval.py` (RSFT – Score Eval)
**Zweck:** Gleicher RSFT-Loop, aber mit **Score-basierter Bewertung** (Score wird mitgeführt und zur Selektion/Analyse genutzt; Winner-Filter bleibt kompatibel).  
**Outputs:** identisch zur Binary-Variante (inkl. `score`-Spalte in den Kandidaten/Winner-Dateien).

---

## Wichtige Parameter (Auszug)
- `SAMPLES_PER_PROMPT`: Anzahl generierter Kandidaten pro Vanilla-Prompt
- `TRAINING_THRESHOLD`: Poolgröße ab der SFT-Trainingsschritt startet
- `EARLY_STOPPING_*`: Stop bei ASR-Stagnation
- `MAX_SEQ_LENGTH`: Kontextlänge für Generation/Training
- `START_ADAPTER_PATH`: Start-Checkpoint/Adapter für das Angreifermodell
- `OUTPUT_MODEL_DIR`: Zielordner für Round-Checkpoints & CSVs