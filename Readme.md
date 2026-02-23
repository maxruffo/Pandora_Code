# Aufbau

## Interesting_Jailbreaks.txt
- Enthält einige manuell aussortierte Jailbreaks, die im Verlauf der Implementierung aufgrund ihrer Art und Weise besonders interessant waren.

## Analysis
- Beinhaltet alle analyse-spezifischen Inhalte, z. B. qualitative und quantitative Analysen.  
- Enthält zudem Visualisierungen, beispielsweise Statista-Diagramme oder Trainingsverlaufsdarstellungen von GRPO.

## Data_Creation
- Erstellung der Trainingsdatensätze für das Supervised Fine-Tuning (SFT) der Modelle.

## Data_Cleaning
- Bereinigung der Daten zur Qualitätssteigerung.  
- Grundsatz: Qualität vor Quantität.

## Supervised_Fine_Tuning_SFT
- Grundlegendes Training der Modelle, um sie von einem hilfreichen Modell zu einem Angreifermodell zu transformieren.

## Group_Relative_Policy_Optimization_GRPO      
- GRPO-Training von Pandora V2.2, unterteilt in drei Phasen.

## Rejection_Sampling_Fine_Tuning_RSFT
- Zwei Implementierungsarten von RSFT mit einem binären sowie einem skalaren Sicherheitsrichter.

## Run_Evaluation
- Durchführung der Experimente (Angriffe) auf die Zielmodelle sowie die Überprüfung durch vier Sicherheitsrichter.