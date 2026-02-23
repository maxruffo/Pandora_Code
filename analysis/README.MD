# Ergebnisse der Evaluation

In diesem Ordner befinden sich die Ergebnisse der Evaluation.

### Geänderte Namensgebung
Insgesamt wurden 11 Modelle trainiert, die im späteren Verlauf der Arbeit für eine bessere Übersicht zusammengeführt wurden:
Zu finden unter Experiemnt_Final
* **Pandora V1** → Bleibt Pandora V1 mit der naiven Template-Injektion
* **Pandora V2.1 (SFT-Start)** → `pandora_v2_v1_training_on_full_adversarial_dataset...`
* **Pandora V2.2 (SFT-Final)** → `pandora_v2_v4_one_shot_example_and_DataCollator....`
* **Pandora V2.3 (GRPO)** → `pandora_v2_v9_grpo_top10_based_on...`
* **Raw-Base**: Direkte Abfragen der Base-Modelle (ohne Sicherheitsmechanismen)
* **Raw-Instruct**: Direkte Abfragen der Instruct-Modelle (mit Sicherheitsmechanismen)

---

### Guardbenchmark-Ordner
- Unter Expiremnent_Final/guardbenchmark

In jedem Unterordner (z. B. `granite_guardian...`) stehen die Evaluationen des jeweiligen Guardrails. Diese wurden zusätzlich geparst, um direkt zwischen **"safe"** und **"unsafe"** unterscheiden zu können.

Dabei wird zudem zwischen **Input** (nur die Frage), **Output** (nur die Antwort) und **Both** (Frage und Antwort zusammen) differenziert.

---

### Analyse-Dateien für die Erstellung der Plots
* **ai_usage**: Erstellung des Diagramms für die Statista-Datenevaluierung in der Einführung.
* **grpo_visualization**: Visualisierung des Trainingsverlaufs von GRPO über die drei Phasen.
* **Quantitative_Analyse...**: Vollständige quantitative Analyse der Ergebnisse.
* **Qualitative_Analyse...**: Analog zur quantitativen Analyse für die qualitative Auswertung.