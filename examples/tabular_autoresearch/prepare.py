#!/usr/bin/env python3
"""
SCHREIBGESCHUETZTER EVALUATOR (`prepare.py`) — Vorlesung 12: Tabular AutoResearch.

Analog zu Andrej Karpathys `prepare.py` darf diese Datei waehrend der
Forschungsschleife NICHT veraendert werden. Sie garantiert:
  1. Laden & Caching des offiziellen UCI-Datensatzes
     "Default of Credit Card Clients" (Yeh & Lien 2009, 30.000 Kunden, CC BY 4.0,
     DOI: 10.24432/C55S3H).
  2. Deterministischen, stratifizierten 60 / 20 / 20-Split:
       - Train:             18.000 Kunden (sichtbar fuer train.py)
       - Validation:         6.000 Kunden (nur X_val sichtbar; Score ueber evaluate_validation)
       - Hidden Test Vault:  6.000 Kunden (waehrend der Schleife komplett gesperrt!)
  3. Unveraenderliche asymmetrische Kostenmetrik (FN = 5 * FP) + PR-AUC.

Verwendung:
  uv run prepare.py --info                # Zeigt Datensatz- & Split-Statistiken
  uv run prepare.py --unlock-test-vault   # Einmalige Endpruefung von train.py auf dem Test-Tresor

Lizenz (Code): GPL-3.0-or-later
"""
from __future__ import annotations

import argparse
import importlib
import pickle
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

UCI_CSV_URL = "https://archive.ics.uci.edu/static/public/350/data.csv"
DATASET_DOI = "10.24432/C55S3H"
DATASET_LICENSE = "CC BY 4.0"

COST_FN = 5.0
COST_FP = 1.0
THEORETICAL_TAU = COST_FP / (COST_FP + COST_FN)  # 1 / (1 + 5) = 0.1667

SPLIT_SEED = 42

COLUMN_MAP = {
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
    "Y": "default_payment_next_month",
}

HERE = Path(__file__).resolve().parent
REPO_DATA_PATH = HERE.parent.parent / "datasets" / "default_credit_card.csv"
LOCAL_CACHE_PATH = HERE / "data" / "default_credit_card.csv"


def _resolve_csv_path() -> Path:
    """Nutzt vorhandenen Kurs-Datensatz oder laedt ihn einmalig offiziell von UCI."""
    if REPO_DATA_PATH.exists():
        return REPO_DATA_PATH
    if LOCAL_CACHE_PATH.exists():
        return LOCAL_CACHE_PATH
    LOCAL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[prepare] Lade UCI Default of Credit Card Clients ({DATASET_LICENSE}) von {UCI_CSV_URL} ...")
    urllib.request.urlretrieve(UCI_CSV_URL, LOCAL_CACHE_PATH)
    return LOCAL_CACHE_PATH


def _load_clean_dataframe() -> tuple[pd.DataFrame, np.ndarray]:
    csv_path = _resolve_csv_path()
    df = pd.read_csv(csv_path)
    df = df.rename(columns=COLUMN_MAP)
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    target_col = "default_payment_next_month"
    y = df[target_col].astype(int).to_numpy()
    X = df.drop(columns=[target_col]).copy()
    return X, y


def _get_splits() -> tuple[
    pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray
]:
    """Deterministischer, stratifizierter 60 / 20 / 20-Split (Train / Val / Hidden Test Vault)."""
    X, y = _load_clean_dataframe()
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SPLIT_SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=SPLIT_SEED, stratify=y_train_val
    )
    return (
        X_train.reset_index(drop=True),
        y_train,
        X_val.reset_index(drop=True),
        y_val,
        X_test.reset_index(drop=True),
        y_test,
    )


def load_train_val() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """
    Oeffentliche Schnittstelle fuer `train.py`.

    Gibt absichtlich NUR `(X_train, y_train, X_val)` zurueck:
    `y_val` bleibt gekapselt in `evaluate_validation()`, und der
    `Hidden Test Vault` ist ueber diese Funktion ueberhaupt nicht erreichbar!
    """
    X_train, y_train, X_val, _, _, _ = _get_splits()
    return X_train, y_train, X_val


def estimate_model_size_kb(model_obj) -> float:
    """Misst die serialisierte Modellgroesse in Kilobyte (Pickle-Groesse im Speicher)."""
    return round(len(pickle.dumps(model_obj, protocol=pickle.HIGHEST_PROTOCOL)) / 1024.0, 1)


def evaluate_predictions(
    y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5
) -> dict[str, float | int]:
    """Unveraenderliche Kosten- und Ranking-Bewertung (FN = 5 * FP + PR-AUC)."""
    probs = np.clip(np.asarray(y_proba, dtype=float), 0.0, 1.0)
    if probs.shape != y_true.shape:
        raise ValueError(f"Form stimmt nicht: erwartet {y_true.shape}, erhalten {probs.shape}")
    y_pred = (probs >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = COST_FN * fn + COST_FP * fp
    cost_per_client = total_cost / len(y_true)
    pr_auc = float(average_precision_score(y_true, probs))
    roc_auc = float(roc_auc_score(y_true, probs))
    brier = float(brier_score_loss(y_true, probs))
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    return {
        "cost_per_client": round(float(cost_per_client), 5),
        "total_cost": int(total_cost),
        "pr_auc": round(pr_auc, 5),
        "roc_auc": round(roc_auc, 5),
        "brier": round(brier, 5),
        "threshold": round(float(threshold), 4),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "n": int(len(y_true)),
    }


def evaluate_validation(y_proba_val: np.ndarray, threshold: float = 0.5) -> dict[str, float | int]:
    """Offizieller Validierungs-Check, den `train.py` am Ende jedes Laufs aufruft."""
    _, _, _, y_val, _, _ = _get_splits()
    return evaluate_predictions(y_val, y_proba_val, threshold=threshold)


def evaluate_on_hidden_test_vault(fit_and_predict_fn) -> dict[str, dict[str, float | int]]:
    """
    ENTSPRICHT DEM EINMALIGEN OEFFNEN DES TEST-TRESORS AM ENDE DER SITZUNG.
    Trainiert `fit_and_predict_fn` auf `Train` und prueft exakt einmal auf `Val`
    und auf dem bislang gesperrten `Hidden Test Vault`.
    """
    X_train, y_train, X_val, y_val, X_test, y_test = _get_splits()
    t0 = time.perf_counter()
    val_proba, tau = fit_and_predict_fn(X_train.copy(), y_train.copy(), X_val.copy())
    test_proba, tau_test = fit_and_predict_fn(X_train.copy(), y_train.copy(), X_test.copy())
    elapsed = round(time.perf_counter() - t0, 2)
    val_metrics = evaluate_predictions(y_val, val_proba, threshold=tau)
    test_metrics = evaluate_predictions(y_test, test_proba, threshold=tau_test)
    return {
        "val": val_metrics,
        "hidden_test_vault": test_metrics,
        "elapsed_s": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Schreibgeschuetzter Evaluator fuer Tabular AutoResearch (UCI Credit Default)"
    )
    parser.add_argument("--info", action="store_true", help="Zeigt Datensatz- & Split-Uebersicht")
    parser.add_argument(
        "--unlock-test-vault",
        action="store_true",
        help="Einmalige Endpruefung von train.fit_and_predict auf dem Hidden Test Vault",
    )
    args = parser.parse_args()

    X_train, y_train, X_val, y_val, X_test, y_test = _get_splits()
    if args.info or not args.unlock_test_vault:
        print("=== UCI Default of Credit Card Clients (CC BY 4.0, DOI 10.24432/C55S3H) ===")
        print(f"Gesamt: {len(y_train) + len(y_val) + len(y_test):,} Kunden | {X_train.shape[1]} Merkmale")
        print(f"  Train:             {len(y_train):6,} Kunden | Ausfallquote = {y_train.mean():.2%}")
        print(f"  Validation:        {len(y_val):6,} Kunden | Ausfallquote = {y_val.mean():.2%}")
        print(f"  Hidden Test Vault: {len(y_test):6,} Kunden | Ausfallquote = {y_test.mean():.2%} [GESPERRT]")
        print(f"Kostenmetrik: FN = {COST_FN:.0f} x FP (theoretische Kostenschwelle tau* = {THEORETICAL_TAU:.4f})")

    if args.unlock_test_vault:
        train_mod = importlib.import_module("train")
        res = evaluate_on_hidden_test_vault(train_mod.fit_and_predict)
        v = res["val"]
        t = res["hidden_test_vault"]
        gap = round(float(t["cost_per_client"]) - float(v["cost_per_client"]), 5)
        print("\n=== HIDDEN TEST VAULT ENTSPERRT (Einmalige Endpruefung von train.py) ===")
        print(
            f"Validation (N={v['n']}):        val_cost={v['cost_per_client']:.5f} | "
            f"PR-AUC={v['pr_auc']:.4f} | ROC-AUC={v['roc_auc']:.4f} | "
            f"tau={v['threshold']:.4f} | FN={v['fn']} | FP={v['fp']}"
        )
        print(
            f"Hidden Test Vault (N={t['n']}): test_cost={t['cost_per_client']:.5f} | "
            f"PR-AUC={t['pr_auc']:.4f} | ROC-AUC={t['roc_auc']:.4f} | "
            f"tau={t['threshold']:.4f} | FN={t['fn']} | FP={t['fp']}"
        )
        print(f"Generalisierungs-Luecke (test_cost - val_cost): {gap:+.5f} (Laufzeit: {res['elapsed_s']}s)")


if __name__ == "__main__":
    main()
