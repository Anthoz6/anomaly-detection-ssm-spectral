"""
kalman.py — Filtro de Kalman escalar para suavizado de probabilidades de anomalía.

Modelo de espacio de estados (Bloque 1.7):
    Estado (proceso):    s_{t+1} = s_t + w_t,    w_t ~ N(0, sigma_w^2)
    Observación:         p_t    = s_t + v_t,    v_t ~ N(0, sigma_v^2)

Ecuaciones derivadas:
    Predicción:   s_{t|t-1} = s_{t-1|t-1}
                  P_{t|t-1} = P_{t-1|t-1} + sigma_w^2

    Ganancia:     K_t = P_{t|t-1} / (P_{t|t-1} + sigma_v^2)

    Actualización: s_{t|t} = s_{t|t-1} + K_t * (p_t - s_{t|t-1})
                   P_{t|t} = (1 - K_t) * P_{t|t-1}
"""

from typing import List


class KalmanSmoother:
    """
    Filtro de Kalman escalar para suavizar la secuencia de probabilidades
    producidas por AnomalyDetector.

    Args:
        sigma_w2: Varianza del ruido de proceso (qué tan rápido cambia el estado real).
        sigma_v2: Varianza del ruido de observación (cuánto ruido tiene la medición).
    """

    def __init__(self, sigma_w2: float, sigma_v2: float):
        self.sigma_w2 = sigma_w2
        self.sigma_v2 = sigma_v2
        self._reset_state()

    def _reset_state(self) -> None:
        # Inicialización: incertidumbre máxima, prior en 0.5 (sin información)
        self.s_hat = 0.5
        self.P = 1.0

    def reset(self) -> None:
        """Reinicia el estado interno del filtro."""
        self._reset_state()

    def update(self, p_t: float) -> float:
        """
        Ejecuta un paso de predicción + actualización del filtro.

        Args:
            p_t: probabilidad de anomalía observada en el instante t (en [0,1]).
        Returns:
            s_hat: estimación suavizada del estado s_t.
        """
        # --- Paso de predicción ---
        s_pred = self.s_hat                      # s_{t|t-1} = s_{t-1|t-1}  (random walk)
        P_pred = self.P + self.sigma_w2          # P_{t|t-1} = P_{t-1|t-1} + sigma_w^2

        # --- Ganancia de Kalman ---
        K = P_pred / (P_pred + self.sigma_v2)    # K_t in (0, 1)

        # --- Paso de actualización ---
        self.s_hat = s_pred + K * (p_t - s_pred)  # s_{t|t}
        self.P = (1.0 - K) * P_pred               # P_{t|t}

        return self.s_hat

    def smooth_sequence(self, probabilities: List[float]) -> List[float]:
        """
        Aplica el filtro a una secuencia completa de probabilidades.

        Args:
            probabilities: lista de P(anomalía) para cada ventana de test.
        Returns:
            smoothed: lista de probabilidades suavizadas.
        """
        self.reset()
        return [self.update(p) for p in probabilities]
