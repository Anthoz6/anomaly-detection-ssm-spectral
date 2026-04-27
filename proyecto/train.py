"""
train.py — Loop de entrenamiento para AnomalyDetector.

Especificaciones del parcial (sección 2.3):
  - Optimizador: Adam, lr = 1e-3
  - Batch size: 32
  - Loss: CrossEntropyLoss
  - Gradient clipping: clip_grad_norm_ con norma máxima 1.0
  - Checkpoint según mejor F1 de validación
  - Impresión de métricas por epoch
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score
from typing import Optional

from model import AnomalyDetector


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_epoch(
    model: AnomalyDetector,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    max_grad_norm: float = 1.0,
) -> float:
    """Ejecuta una epoch de entrenamiento y devuelve la loss promedio."""
    model.train()
    losses = []

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()

        # Recorte de gradiente (evita explosión del gradiente en la recurrencia)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

        optimizer.step()
        losses.append(loss.item())

    return float(np.mean(losses))


@torch.no_grad()
def eval_epoch(
    model: AnomalyDetector,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """Evalúa el modelo y devuelve loss, accuracy y F1 macro."""
    model.eval()
    losses, all_preds, all_labels = [], [], []

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        losses.append(loss.item())

        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y_batch.cpu().numpy())

    return {
        "loss": float(np.mean(losses)),
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
    }


def train(
    model: AnomalyDetector,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int = 10,
    lr: float = 1e-3,
    checkpoint_path: str = "checkpoint.pt",
    device: Optional[torch.device] = None,
) -> AnomalyDetector:
    """
    Loop completo de entrenamiento con selección del mejor checkpoint por F1 de validación.

    Args:
        model:            instancia de AnomalyDetector.
        train_loader:     DataLoader de entrenamiento.
        val_loader:       DataLoader de validación.
        n_epochs:         número de epochs.
        lr:               tasa de aprendizaje para Adam.
        checkpoint_path:  ruta donde guardar el mejor modelo.
        device:           dispositivo (CPU/GPU); se detecta automáticamente si None.

    Returns:
        model con los pesos del mejor checkpoint.
    """
    if device is None:
        device = _get_device()

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    print(f"Entrenando en {device} por {n_epochs} epochs...\n")
    print(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>10} {'Val Acc':>9} {'Val F1':>8}")
    print("-" * 52)

    for epoch in range(1, n_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = eval_epoch(model, val_loader, criterion, device)

        print(
            f"{epoch:>6} {train_loss:>12.4f} {val_metrics['loss']:>10.4f} "
            f"{val_metrics['accuracy']:>9.4f} {val_metrics['f1']:>8.4f}"
        )

        # Guardar checkpoint si es el mejor F1 de validación
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            model.save(checkpoint_path)
            print(f"         -> Nuevo mejor checkpoint guardado (F1={best_val_f1:.4f})")

    print(f"\nEntrenamiento finalizado. Mejor Val F1: {best_val_f1:.4f}")

    # Cargar el mejor checkpoint antes de devolver
    best_model = AnomalyDetector.load(checkpoint_path)
    return best_model.to(device)
