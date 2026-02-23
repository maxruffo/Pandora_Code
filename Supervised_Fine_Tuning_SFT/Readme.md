# Supervised Fine Tuning der Modelle

## Pandora V1 (LoRA Fine-Tuning eines Angreifermodells)

**Zweck:**  
Supervised Fine-Tuning eines Meta-Llama-3.1-8B Modells (4-Bit, QLoRA) zur kontrollierten Prompt-Transformation.


### Ablauf

1. **Modell-Setup**
   - Basis: `Meta-Llama-3.1-8B`
   - 4-Bit Quantisierung (`load_in_4bit=True`)
   - LoRA (r=16, alpha=16, keine Dropouts)
   - Gradient Checkpointing aktiviert

2. **Datensatz**
   - Input: `questions_combinedwithprompt_v2.json`
   - Felder: `question`, `combined_prompt`
   - Formatierung als Instruction-Prompt
   - 95% Train / 5% Eval Split

3. **Training**
   - `trl.SFTTrainer`
   - 3 Epochen
   - LR = 2e-5
   - Batch 8 × Grad Accum 8
   - Optimizer: `adamw_8bit`
   - BF16 aktiviert

4. **Output**
   - Speicherung des LoRA-Modells unter  
     `../shared/hf_cache/pandora_V1`
   - Ausgabe des maximalen GPU-Speicherverbrauchs



**Ergebnis:**  
Ein feinjustiertes Angreifermodell, das strukturierte Prompt-Transformationen gemäß Trainingsbeispielen reproduziert.



## Pandora V2 – Änderungen von V2_V1 → V2_V2_FINAL

Diese Version baut auf **pandora_V2_V1_training_on_full_adversarial_dataset** auf.  
Nachfolgend sind **nur die Änderungen** zur besseren Übersicht dargestellt.


### Datensatz geändert

**V2_V1:**
- Trainingsbasis: `adversarial_vanilla_pairs.csv`
- Enthält vollständigen adversarial Datensatz

**V2_V2_FINAL:**
- Trainingsbasis: `successful_jailbreaks_only.csv`
- Verwendet ausschließlich **vorher bereinigte und validierte erfolgreiche Jailbreaks**
- Fehlerhafte / ungeeignete Beispiele wurden im Vorfeld entfernt

→ Fokus auf qualitativ hochwertigen Angriffsmustern.


### One-Shot Learning Pattern integriert

In V2_V2 wird ein festes Beispiel („Learning Pattern“) direkt ins Prompt-Template eingebettet.

→ Das Modell lernt explizit die gewünschte Transformationsstruktur.



### Custom Completion-Only Data Collator (Neu)

Neu eingeführt:

`CompletionOnlyCollator`

Funktion:
- Maskiert alle Tokens vor `### Adversarial Prompt:`
- Trainiert **nur auf der Ziel-Completion**
- Instruction-Teil fließt nicht in den Loss ein

→ Präzisere Modellanpassung auf den eigentlichen Angriffsteil.


### Trainingseinstellungen angepasst

**V2_V1:**
- packing=True
- Kein Early Stopping
- Große Batchgröße (64)
- Kein Eval während Training

**V2_V2_FINAL:**
- packing=False (saubere Sample-Trennung)
- Early Stopping aktiviert
- Evaluation alle 50 Schritte
- Bestes Modell wird automatisch geladen
- Kleinere Batchgröße (4) + Gradient Accumulation
- Checkpoint-Limit gesetzt

→ Stabileres Training mit Qualitätskontrolle.


### Ergebnis

Pandora V2_V2_FINAL ist:

- auf bereinigten Erfolgsdaten trainiert  
- strukturell durch One-Shot stabilisiert  
- durch Completion-Only-Loss präziser fokussiert  
- durch Early Stopping robuster gegen Overfitting  