"""
data.py — Pipeline de datos para UNSW-NB15.

Pasos:
  1. Carga de CSV(s) y unión si hay múltiples archivos.
  2. Codificación de variables categóricas (proto, service, state).
  3. Normalización MinMax ajustada SOLO sobre el conjunto de entrenamiento.
  4. Balanceo de clases: SMOTE + RandomUnderSampler.
  5. Dataset de ventana deslizante compatible con DataLoader.
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from typing import Tuple


# Columnas categóricas según el esquema UNSW-NB15
CATEGORICAL_COLS = ["proto", "service", "state"]
# Columnas a descartar (no son features)
DROP_COLS = ["id", "attack_cat", "label", "Label"]


class SlidingWindowDataset(Dataset):
    """
    Dataset de ventana deslizante sobre una secuencia de registros.

    Cada elemento (X_window, y) consiste en:
        X_window: tensor de forma (seq_len, n_features)
        y:        etiqueta del último paso de la ventana (0=normal, 1=ataque)
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int = 32):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.X) - self.seq_len + 1)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_win = self.X[idx : idx + self.seq_len]        # (seq_len, n_features)
        label = self.y[idx + self.seq_len - 1]           # etiqueta del último paso
        return x_win, label


def _load_csvs(data_path: str) -> pd.DataFrame:
    """Carga uno o varios CSV etiquetados desde data_path (archivo o directorio)."""
    if os.path.isdir(data_path):
        all_files = sorted(glob.glob(os.path.join(data_path, "*.csv")))
        labeled = []
        for f in all_files:
            df = pd.read_csv(f, low_memory=False, nrows=1)
            # Normalizar nombres de columnas (quitar BOM)
            df.columns = df.columns.str.lstrip("﻿")
            has_label = any(c.lower() in ["label", "class"] for c in df.columns)
            if has_label:
                full = pd.read_csv(f, low_memory=False)
                full.columns = full.columns.str.lstrip("﻿")
                labeled.append(full)
        if not labeled:
            raise FileNotFoundError(f"No se encontraron CSV con columna 'label' en {data_path}")
        return pd.concat(labeled, ignore_index=True)
    else:
        df = pd.read_csv(data_path, low_memory=False)
        df.columns = df.columns.str.lstrip("﻿")
        return df


def _detect_label_col(df: pd.DataFrame) -> str:
    for candidate in ["label", "Label", "class", "Class"]:
        if candidate in df.columns:
            return candidate
    raise ValueError(f"No se encontró columna de etiqueta en: {list(df.columns)}")


def load_unsw_nb15(
    data_path: str,
    seq_len: int = 32,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    smote_k: int = 5,
    max_samples: int = 80_000,
) -> Tuple[SlidingWindowDataset, SlidingWindowDataset, SlidingWindowDataset, MinMaxScaler, int]:
    """
    Carga y preprocesa UNSW-NB15. Devuelve datasets de train/val/test.

    Args:
        data_path:   ruta al CSV o directorio con CSVs de UNSW-NB15.
        seq_len:     longitud de la ventana deslizante.
        test_size:   fracción del dataset para test.
        val_size:    fracción del total para validación.
        random_state: semilla de reproducibilidad.
        smote_k:     número de vecinos para SMOTE.
        max_samples: límite de registros antes del split (reduce tiempo de SMOTE).

    Returns:
        train_ds, val_ds, test_ds, scaler, n_features
    """
    df = _load_csvs(data_path)

    # Submuestreo estratificado para limitar tiempo de procesamiento
    label_col_check = _detect_label_col(df)
    if len(df) > max_samples:
        df = df.groupby(label_col_check, group_keys=False).apply(
            lambda g: g.sample(
                n=int(max_samples * len(g) / len(df)),
                random_state=random_state,
            )
        ).reset_index(drop=True)
    label_col = _detect_label_col(df)

    y = df[label_col].astype(int).values

    # Eliminar columnas no-feature
    drop = [c for c in DROP_COLS if c in df.columns]
    X_df = df.drop(columns=drop)

    # Codificación de variables categóricas con LabelEncoder
    for col in CATEGORICAL_COLS:
        if col in X_df.columns:
            le = LabelEncoder()
            X_df[col] = le.fit_transform(X_df[col].astype(str))

    # Convertir a float32 y rellenar NaN con 0
    X = X_df.fillna(0).values.astype(np.float32)

    # División train / (val+test) / test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    val_frac = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_frac, random_state=random_state, stratify=y_train
    )

    # Normalización MinMax ajustada SOLO en train (evita fuga de información)
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Balanceo de clases en train: SMOTE + RandomUnderSampler
    smote = SMOTE(random_state=random_state, k_neighbors=smote_k)
    rus = RandomUnderSampler(random_state=random_state)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    X_train, y_train = rus.fit_resample(X_train, y_train)

    n_features = X_train.shape[1]

    train_ds = SlidingWindowDataset(X_train, y_train, seq_len)
    val_ds = SlidingWindowDataset(X_val, y_val, seq_len)
    test_ds = SlidingWindowDataset(X_test, y_test, seq_len)

    return train_ds, val_ds, test_ds, scaler, n_features


def make_loaders(
    train_ds: SlidingWindowDataset,
    val_ds: SlidingWindowDataset,
    test_ds: SlidingWindowDataset,
    batch_size: int = 32,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Crea los DataLoaders de train, val y test."""
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
