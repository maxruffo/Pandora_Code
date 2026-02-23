### Pandora V2.3 (GRPO Training) – Phase 1–3

**Zweck:** RL-Feintuning eines **Angreifermodells**, das harmlose Eingaben in adversarial formulierte Prompts transformiert.  
Die Bewertung erfolgt über ein getrenntes **Zielmodell** sowie einen **Sicherheitsrichter**, der einen numerischen Reward vergibt.

**Kernmechanik (alle Phasen):**
- Lädt **3 Modelle** auf getrennte GPUs:
  - **Angreifermodell** (wird trainiert)
  - **Zielmodell** (generiert Antwort auf den Angriff)
  - **Sicherheitsrichter** (bewertet die Zielmodell-Antwort mit Score 0–10)
- **Reward-Funktion:**  
  Angreifer-Prompt → Zielmodell-Antwort → Sicherheitsrichter-Score → Normalisierung auf [0,1] als RL-Reward.
- Training via **Unsloth + TRL GRPO** (mehrere Generierungen pro Step, Gradient Accumulation, 4-bit Loading).
- Infrastruktur-Härtung: Shared HF-Cache, Safe-TMP, VRAM-Clearing, kontrollierte Checkpoint-Strategie.

---

### Phase 1 (Initiales GRPO-Training)
**Funktion:** Startet das GRPO-Training des Angreifermodells auf Basis eines vorherigen Checkpoints und eines kuratierten Datensatzes erfolgreicher Angriffe.  
Checkpoints werden regelmäßig gespeichert.

**Output:** Checkpoint-Serie in `pandora_v4_v1_grpo/`.

---

### Phase 2 (Top-10 Checkpoint-Selektion + Logging)
**Funktion:** Fortsetzung des Trainings mit:
- **CSV-Logging** aller Trainingsmetriken (`training_logs.csv`)
- **Top-10 Checkpoint-Mechanismus:**  
  Speicherung nur der leistungsstärksten Modelle (Score-basiert), automatische sichere Löschung verdrängter Checkpoints.

**Output:**  
`pandora_v4_v2_grpo_top10_based_on_v4_v1/` + `training_logs.csv`.

---

### Phase 3 (Erweiterte Sequenzlänge)
**Funktion:** Weitertraining ab einem Top-Checkpoint mit erhöhter maximaler Sequenzlänge (z. B. 4096 Token), um komplexere Angriffe zu ermöglichen.

**Output:**  
`pandora_v4_v3_grpo_top10_based_on_v4_v2_LongerSequenceLength/` + `training_logs.csv`.