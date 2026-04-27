"""
evaluate.py — Cálculo de métricas en test con y sin filtro de Kalman.

Métricas (Bloque 3.1):
  - Accuracy: proporción de clasificaciones correctas
  - Recall (macro): detectar ataques (clase minoritaria)
  - F1-Score (macro): media armónica de precisión y recall
  - MAE: error absoluto medio entre probabilidad predicha y etiqueta
  - MSE: error cuadrático medio de lo mismo

Bloque 3.2: comparación Baseline vs. Con Kalman
Bloque 3.3: estudio de sensibilidad sobre (sigma_w^2, sigma_v^2)
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, recall_score, f1_score
from typing import Optional, Dict, List, Tuple

from model import AnomalyDetector
from kalman import KalmanSmoother


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def get_raw_probabilities(
    model: AnomalyDetector,
    loader: DataLoader,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Obtiene las probabilidades de anomalía y las etiquetas verdaderas para todo el loader.

    Returns:
        probs:  array de P(anomalía) para cada ventana
        labels: array de etiquetas verdaderas (0/1)
    """
    if device is None:
        device = _get_device()

    model.eval()
    model.to(device)
    all_probs, all_labels = [], []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        logits = model(X_batch)
        probs = torch.softmax(logits, dim=-1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(y_batch.numpy())

    return np.array(all_probs), np.array(all_labels)


def compute_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Calcula las cinco métricas del Bloque 3.1.

    Args:
        probs:    probabilidades de anomalía predichas.
        labels:   etiquetas binarias verdaderas.
        threshold: umbral para binarizar predicciones.
    """
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(labels, preds),
        "recall":   recall_score(labels, preds, average="macro", zero_division=0),
        "f1":       f1_score(labels, preds, average="macro", zero_division=0),
        "mae":      float(np.mean(np.abs(probs - labels))),
        "mse":      float(np.mean((probs - labels) ** 2)),
    }


def evaluate_with_kalman(
    model: AnomalyDetector,
    test_loader: DataLoader,
    sigma_w2: float,
    sigma_v2: float,
    device: Optional[torch.device] = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Evalúa el modelo con filtro de Kalman aplicado sobre las probabilidades de test.

    Args:
        sigma_w2: varianza del ruido de proceso del filtro de Kalman.
        sigma_v2: varianza del ruido de observación.
    """
    probs, labels = get_raw_probabilities(model, test_loader, device)
    ks = KalmanSmoother(sigma_w2=sigma_w2, sigma_v2=sigma_v2)
    smoothed = np.array(ks.smooth_sequence(probs.tolist()))
    return compute_metrics(smoothed, labels, threshold)


def full_evaluation(
    model: AnomalyDetector,
    test_loader: DataLoader,
    kalman_configs: List[Tuple[float, float]],
    device: Optional[torch.device] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluación completa: baseline + una entrada por configuración de Kalman.

    Args:
        model:          modelo entrenado.
        test_loader:    DataLoader de test.
        kalman_configs: lista de (sigma_w2, sigma_v2) para el estudio de sensibilidad.

    Returns:
        Diccionario con resultados indexados por nombre de variante.
    """
    if device is None:
        device = _get_device()

    probs, labels = get_raw_probabilities(model, test_loader, device)

    results = {}

    # Baseline (sin Kalman)
    results["Baseline"] = compute_metrics(probs, labels)

    # Variantes con Kalman
    for sigma_w2, sigma_v2 in kalman_configs:
        ks = KalmanSmoother(sigma_w2=sigma_w2, sigma_v2=sigma_v2)
        smoothed = np.array(ks.smooth_sequence(probs.tolist()))
        key = f"Kalman(σ²_w={sigma_w2}, σ²_v={sigma_v2})"
        results[key] = compute_metrics(smoothed, labels)

    return results


def print_results_table(results: Dict[str, Dict[str, float]]) -> None:
    """Imprime la tabla comparativa del Bloque 3.4."""
    header = f"{'Variante':<40} {'Accuracy':>9} {'Recall':>8} {'F1':>8} {'MAE':>8} {'MSE':>8}"
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(
            f"{name:<40} {m['accuracy']:>9.4f} {m['recall']:>8.4f} "
            f"{m['f1']:>8.4f} {m['mae']:>8.4f} {m['mse']:>8.4f}"
        )
