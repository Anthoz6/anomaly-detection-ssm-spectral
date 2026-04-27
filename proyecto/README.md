# Anomaly Detection — SSM + Spectral Analysis

Detección de anomalías en tráfico de red mediante una arquitectura híbrida que combina modelos de espacio de estados selectivos (SSM) con análisis espectral via FFT, más un filtro de Kalman como post-procesamiento.

**Curso:** Matemáticas Computacionales — Ingeniería de Sistemas  
**Dataset:** UNSW-NB15  
**Framework:** PyTorch

---

## Arquitectura

```
Input → input_proj → ┌─ TemporalBlock x2 (SSM selectivo) ─┐
                     │                                      ├→ Fusion (α, β) → GAP → Classifier
                     └─ SpectralBlock (FFT)  ───────────────┘
                                          ↓
                              KalmanSmoother (post-procesamiento)
```

- **SelectiveSSM:** recurrencia lineal diagonal con Δ, B, C dependientes de la entrada
- **SpectralBlock:** DFT → top-K frecuencias → filtro complejo aprendible → IDFT
- **Fusion:** `z = α ⊙ x_temporal + β ⊙ x_spectral` con α, β aprendibles
- **KalmanSmoother:** suavizado escalar de probabilidades de anomalía

---

## Estructura del proyecto

```
proyecto/
├── model.py        # Arquitectura completa
├── data.py         # Pipeline de datos UNSW-NB15
├── kalman.py       # Filtro de Kalman escalar
├── train.py        # Loop de entrenamiento
├── evaluate.py     # Cálculo de métricas
├── notebook.ipynb  # Ejecución completa paso a paso
├── checkpoint.pt   # Modelo entrenado
└── README.md
```

---

## Cómo correr

### 1. Instalar dependencias

```bash
pip install torch numpy pandas scikit-learn imbalanced-learn matplotlib
```

### 2. Descargar el dataset

UNSW-NB15 disponible en:
- https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15

Descargar `UNSW_NB15_training-set.csv` y `UNSW_NB15_testing-set.csv`.

### 3. Entrenar

```python
from data import load_unsw_nb15, make_loaders
from model import AnomalyDetector
from train import train

train_ds, val_ds, test_ds, scaler, n_features = load_unsw_nb15(
    data_path='./data/',
    seq_len=16,
    max_samples=80_000,
)
train_loader, val_loader, _ = make_loaders(train_ds, val_ds, test_ds, batch_size=64)

model = AnomalyDetector(input_dim=n_features, d_model=32, d_state=8, seq_len=16)
best_model = train(model, train_loader, val_loader, n_epochs=5, checkpoint_path='checkpoint.pt')
```

### 4. Cargar modelo y clasificar una ventana nueva

```python
from model import AnomalyDetector
import torch

model = AnomalyDetector.load('checkpoint.pt')
ventana = torch.randn(1, 16, 44)           # (batch, seq_len, n_features)
prob = model.predict_proba(ventana)
print(f'P(anomalía): {prob.item():.4f}')
```

### 5. Notebook completo

Abrir `notebook.ipynb` en Jupyter o Google Colab y ejecutar todas las celdas en orden.

---

## Resultados

| Variante | Accuracy | Recall | F1 | MAE | MSE |
|---|---|---|---|---|---|
| Baseline (sin Kalman) | 0.5837 | 0.5668 | 0.5629 | 0.4164 | 0.3943 |
| Kalman (σ²_w=0.001, σ²_v=0.1) | 0.5284 | 0.5017 | 0.5007 | 0.4745 | **0.3216** |
| Kalman (σ²_w=0.01, σ²_v=0.1) | 0.5366 | 0.5151 | 0.5129 | 0.4623 | 0.3756 |
| Kalman (σ²_w=0.1, σ²_v=0.1) | 0.5745 | 0.5571 | **0.5534** | 0.4400 | 0.3947 |

El filtro de Kalman mejora MSE (suaviza ruido continuo) pero reduce F1 (atrasa detección de ataques abruptos). El mejor F1 lo da el baseline; el mejor MSE lo da Kalman con suavizado agresivo.

---

## Entorno recomendado

Google Colab con GPU T4 (gratuito). Tiempo estimado de entrenamiento: 5-10 minutos.
