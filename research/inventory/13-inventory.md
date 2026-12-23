# Inventar & Quellen-Notizen: Vorlesung 13 (Reinforcement Learning)

## 1. Original-PPTX-Extraktion
- **Quelle:** `original_material/Vorlesung 13 - Ausblick, Machine Learning in der Cloud und Reinforcement Learning.pptx`
- **Umfang:** 40 Folien, 40 Mediendateien (inkl. 3 MP4-Videos: `media1.mp4` `success_run_v13`, `media2.mp4` `vertical_failure_deterministic`, `media3.mp4` `sonic_victory_standardized`), keine ausgefüllten Sprechernotizen.
- **Entscheidungen (abgestimmt vor Schritt C):**
  - **Cloud-Block (Folien 5–8):** Bereits kanonisch in VL 01, VL 06 (AWS-Architektur) und VL 12 behandelt → kein eigener Block in VL 13, nur kompakter Rückbezug beim RL-Rechenaufwand sowie Cloud-/Colab-Hinweis im Webbuch-Abschluß.
  - **RL-Grundlagen (Folien 9–19):** Übernommen und visuell im Kursstil neu gezeichnet; Typo auf Folie 11 (`Reward At+1` / `State At+1`) korrigiert auf $R_{t+1}, S_{t+1}$; Silver-Taxonomie als eigene `CC BY-SA 4.0`-Grafik mit Actor-Critic als Brücke.
  - **Case Study A (Sonic 2, Folien 12–14, 20–24, 26):** Vollständig übernommen inkl. der 3 nach H.264 (`avc1`, `320×224`, 30 fps, ~2,0–2,5 MB je Clip) konvertierten Videos unter § 51 UrhG; abgeglichen mit `JensKohl/Sonic2_ReinforcementLearning` (`SonicRewardV18` in `src/env_wrappers.py`, `src/ppo.py`, `src/evaluate_hud.py`). Backup-Folien 25 und 37 redundant zusammengeführt.
  - **RL-Grenzen & Realitätscheck:** `JensKohl/AutoResearch_SuperMarioBros` (`autoresearch/Apr8_2026/results.tsv`: 63 reale autonome Läufe à 10 Min., 10 keep / 52 discard / 1 crash, Bestwert 1.734 in Exp 19, 0/63 Zielfahne) als direkter Kontrast zu Karpathys `autoresearch` aus VL 12.
  - **LLM-RL & Weight-Level RSI (Folien 30–32, 38–40):** Gemini-Whiteboard (Folie 31) durch eigenes deutsches 4-Säulen-Diagramm ersetzt; Backup-Folien 38 (RLHF/PPO), 39 (DPO) und 40 (STaR) auf Deutsch nach vorne geholt und um **GRPO / RLVR** (Shao et al. 2024; Lambert et al. 2024; Guo et al. 2025), **RLAIF / Self-Rewarding** (Bai et al. 2022; Yuan et al. 2024), **Reward Model Overoptimization** (Gao et al. 2023) und **Model Collapse** (Shumailov et al., *Nature* 2024) erweitert.
  - **Case Study B:** Reales, reproduzierbares Mini-RLVR / GRPO-Experiment mit pure-PyTorch-LoRA auf `Qwen/Qwen3-0.6B-Base` über zwei deterministisch prüfbare Domänen (Arithmetik + Text-zu-JSON-Extraktion) plus Proxy-Reward-Hacking-Kontroll-Lauf (`assets/figures/src/run_13_qwen3_rlvr.py`).
  - **YouTube-Links (Folie 29) & Literatur (Folien 33–34):** Kuratierte YouTube-Links in Abschnitt 6 (Webbuch); Folie 34 zum 13-Wochen-Kurs-Abschluß ausgebaut.

## 2. Historische Erfinder-Prioritäten („Schmidhuber“-Abgleich)
- Dynamische Programmierung / Bellman-Gleichung: Bellman (1957).
- Temporal-Difference Learning: Sutton (1988); Vorläufer Samuels Checkers (1959).
- Q-Learning: Watkins (1989) & Watkins & Dayan (1992).
- Policy Gradients (REINFORCE): Williams (1992).
- Differenzierbare Weltmodelle / Recurrent World Models: Schmidhuber (1990).
- Experience Replay: Lin (1992); neuronales Selbstspiel: Tesauro (1995, TD-Gammon); Deep Q-Network: Mnih et al. (2015).
- PPO: Schulman et al. (2017); RLHF: Christiano et al. (2017) → Ouyang et al. (2022); DPO: Rafailov et al. (2023); STaR: Zelikman et al. (2022); GRPO: Shao et al. (2024); RLVR: Lambert et al. (2024) & DeepSeek-R1 Guo et al. (2025).
