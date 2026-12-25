#!/usr/bin/env python3
"""
EDITIERBARE MODELLDATEI (`train.py`) — Vorlesung 12: Tabular AutoResearch.

Dies ist die EINZIGE Datei, die Mensch oder KI-Agent waehrend der
Forschungsschleife veraendern duerfen (siehe `program.md`).

Aktueller Stand (Sieger nach 10 AutoResearch-Episoden: Episode 2):
  HistGradientBoostingClassifier auf den 23 Rohmerkmalen mit der theoretischen
  Kostenschwelle tau* = C_FP / (C_FP + C_FN) = 1 / 6 (~0.1667) fuer FN = 5 * FP
  (val_cost = 0.53400, Modellgroesse = 241.6 KB, 0.58 s Laufzeit).

Ausfuehrung:
  uv run train.py

Lizenz (Code): GPL-3.0-or-later
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import prepare

# --- Forschungs-Hyperparameter (Sieger aus 10 Episoden: Episode 2) ---
THRESHOLD = prepare.THEORETICAL_TAU
RANDOM_STATE = 42


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Sieger (Episode 2): unveraenderte 23 Rohmerkmale."""
    return df.copy()


def build_model():
    """Sieger (Episode 2): Kompaktes, unbalanciertes HistGradientBoosting (241.6 KB)."""
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )


def _train_and_eval(
    X_train: pd.DataFrame, y_train: np.ndarray, X_eval: pd.DataFrame
) -> tuple[np.ndarray, float, float]:
    X_tr = engineer_features(X_train)
    X_ev = engineer_features(X_eval)
    model = build_model()
    model.fit(X_tr, y_train)
    proba = model.predict_proba(X_ev)[:, 1]
    size_kb = prepare.estimate_model_size_kb(model)
    return proba, THRESHOLD, size_kb


def fit_and_predict(
    X_train: pd.DataFrame, y_train: np.ndarray, X_eval: pd.DataFrame
) -> tuple[np.ndarray, float]:
    """Oeffentliche Schnittstelle fuer `prepare.py --unlock-test-vault`."""
    proba, tau, _ = _train_and_eval(X_train, y_train, X_eval)
    return proba, tau


def main() -> None:
    t0 = time.perf_counter()
    X_train, y_train, X_val = prepare.load_train_val()
    val_proba, tau, size_kb = _train_and_eval(X_train, y_train, X_val)
    metrics = prepare.evaluate_validation(val_proba, threshold=tau)
    elapsed = round(time.perf_counter() - t0, 2)

    print("=== Tabular AutoResearch Run (train.py -> Validation) ===")
    print(f"val_cost:      {metrics['cost_per_client']:.5f}  (total={metrics['total_cost']}, FN={metrics['fn']}, FP={metrics['fp']})")
    print(f"val_pr_auc:    {metrics['pr_auc']:.5f}  | roc_auc={metrics['roc_auc']:.5f} | brier={metrics['brier']:.5f}")
    print(f"threshold:     {metrics['threshold']:.4f}  | recall={metrics['recall']:.4f} | precision={metrics['precision']:.4f}")
    print(f"model_size_kb: {size_kb:.1f} KB | elapsed_s={elapsed:.2f}")


if __name__ == "__main__":
    main()
