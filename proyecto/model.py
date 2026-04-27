"""
model.py — Arquitectura híbrida SSM + Espectral para detección de anomalías.

Componentes:
  SelectiveSSM   -> SSM selectivo con Delta, B, C dependientes de la entrada (Bloque 1.2)
  TemporalBlock  -> SSM + conv local + SiLU + gating + LayerNorm residual
  SpectralBlock  -> Extracción de features espectrales via FFT (Bloque 1.3)
  Fusion         -> Combinación ponderada con alpha, beta aprendibles (Bloque 1.4)
  AnomalyDetector -> Arquitectura completa con cabeza de clasificación binaria
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SelectiveSSM(nn.Module):
    """
    Selective State Space Model: Delta_t, B_t, C_t dependen de la entrada u_t.

    Discretización ZOH:
        A_bar = exp(Delta_t * A_c),   A_c = -diag(lambda), lambda > 0
        B_bar = Delta_t * B_t          (aprox. Euler para la parte de entrada)

    Recurrencia:
        h_t = A_bar_t * h_{t-1} + B_bar_t * u_t
        y_t = C_t^T h_t + D * u_t
    """

    def __init__(self, d_model: int, d_state: int = 16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # A_c = -diag(exp(A_log))  =>  eigenvalores negativos garantizan estabilidad
        A_log = torch.log(torch.arange(1, d_state + 1, dtype=torch.float32))
        self.A_log = nn.Parameter(A_log.unsqueeze(0).expand(d_model, -1).clone())

        # Proyecciones lineales que generan Delta_t, B_t, C_t desde u_t
        self.delta_proj = nn.Linear(d_model, d_model, bias=True)
        self.B_proj = nn.Linear(d_model, d_state, bias=False)
        self.C_proj = nn.Linear(d_model, d_state, bias=False)

        # Conexión skip (equivale a D en la formulación del espacio de estados)
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """
        Args:
            u: (batch, seq_len, d_model)
        Returns:
            y: (batch, seq_len, d_model)
        """
        B_sz, L, D = u.shape
        N = self.d_state

        # Parámetros continuos (fijos durante forward)
        A_c = -torch.exp(self.A_log)          # (D, N)  — negativos

        # Parámetros dependientes de la entrada (selectivos)
        delta = F.softplus(self.delta_proj(u))  # (B, L, D)  — positivos por softplus
        B_t = self.B_proj(u)                    # (B, L, N)
        C_t = self.C_proj(u)                    # (B, L, N)

        # Discretización ZOH: A_bar[b,t,d,n] = exp(delta[b,t,d] * A_c[d,n])
        A_bar = torch.exp(
            delta.unsqueeze(-1) * A_c.unsqueeze(0).unsqueeze(0)
        )  # (B, L, D, N)

        # B_bar[b,t,d,n] = delta[b,t,d] * B_t[b,t,n]
        B_bar = delta.unsqueeze(-1) * B_t.unsqueeze(2)  # (B, L, D, N)

        # --- Scan vectorizado (sin bucle Python) ---
        # Forma cerrada de la recurrencia h_t = A_bar_t*h_{t-1} + b_t :
        #   h[t] = P[t] * cumsum_t( b[s] / P[s] )
        # donde P[t] = cumprod(A_bar, dim=1) y b[s] = B_bar[s]*u[s].
        # Se opera en log-space para evitar underflow (A_bar ∈ (0,1)).
        b = B_bar * u.unsqueeze(-1)                          # (B, L, D, N)
        log_A = torch.log(A_bar.clamp(min=1e-8))             # (B, L, D, N)
        log_P = torch.cumsum(log_A, dim=1)                   # (B, L, D, N)
        b_over_P = b * torch.exp(-log_P)                     # (B, L, D, N)
        h_all = torch.exp(log_P) * torch.cumsum(b_over_P, dim=1)  # (B, L, D, N)

        # y[t,d] = sum_n C_t[t,n] * h_all[t,d,n]
        y = (h_all * C_t.unsqueeze(2)).sum(-1)               # (B, L, D)
        y = y + self.D * u                                   # skip connection
        return y


class TemporalBlock(nn.Module):
    """
    Bloque temporal: conv local -> SiLU -> SelectiveSSM -> gating -> proyección -> residual.
    LayerNorm aplicado a la entrada (pre-norm).
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        d_inner = d_model * expand

        self.norm = nn.LayerNorm(d_model)
        # Proyección de entrada con x2 para obtener activación y gate en un paso
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)

        # Convolución local causal (depthwise para eficiencia)
        self.conv = nn.Conv1d(
            d_inner, d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=d_inner,
            bias=True,
        )

        self.ssm = SelectiveSSM(d_inner, d_state)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, D)"""
        residual = x
        x = self.norm(x)

        # Proyección y separación gate / main
        xz = self.in_proj(x)                      # (B, L, 2*d_inner)
        x_in, z = xz.chunk(2, dim=-1)             # cada (B, L, d_inner)

        # Convolución local (eje temporal, padding causal)
        x_conv = x_in.transpose(1, 2)             # (B, d_inner, L)
        x_conv = self.conv(x_conv)[..., :x_in.shape[1]]  # recorte causal
        x_conv = x_conv.transpose(1, 2)           # (B, L, d_inner)
        x_conv = F.silu(x_conv)

        # SSM selectivo
        y = self.ssm(x_conv)                      # (B, L, d_inner)

        # Gating: combina salida del SSM con rama z via SiLU
        y = y * F.silu(z)

        # Proyección de vuelta a d_model + conexión residual
        return self.out_proj(y) + residual


class SpectralBlock(nn.Module):
    """
    Extracción de features espectrales (Bloque 1.3):
      (a) DFT con torch.fft.rfft a lo largo del eje temporal
      (b) Retención de las K componentes de mayor magnitud
      (c) Filtro complejo aprendible por canal
      (d) IDFT con torch.fft.irfft para volver al dominio temporal
    """

    def __init__(self, d_model: int, seq_len: int, top_k: Optional[int] = None):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        n_freqs = seq_len // 2 + 1  # simetría conjugada: basta L/2+1 coefs
        self.top_k = top_k if top_k is not None else max(1, n_freqs // 2)

        # Filtro complejo W = W_real + j*W_imag, aprendible por frecuencia y canal
        self.filter_real = nn.Parameter(torch.ones(d_model, n_freqs) * 0.5)
        self.filter_imag = nn.Parameter(torch.zeros(d_model, n_freqs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, D)"""
        B, L, D = x.shape
        n_freqs = L // 2 + 1

        # (a) DFT a lo largo del eje temporal -> X: (B, n_freqs, D)
        X = torch.fft.rfft(x, dim=1)

        # (b) Máscara top-K por magnitud promediada sobre batch y canales
        magnitude = X.abs().mean(dim=(0, 2))  # (n_freqs,)
        k = min(self.top_k, n_freqs)
        _, top_idx = torch.topk(magnitude, k)
        mask = torch.zeros(n_freqs, device=x.device)
        mask[top_idx] = 1.0
        X_masked = X * mask.unsqueeze(0).unsqueeze(-1)  # (B, n_freqs, D)

        # (c) Filtro complejo aprendible: W[d, k] = real + j*imag
        W = torch.complex(
            self.filter_real[:, :n_freqs],
            self.filter_imag[:, :n_freqs],
        )  # (D, n_freqs)
        # Aplicar por canal: X_masked[b, k, d] * W[d, k]
        X_filtered = X_masked * W.t().unsqueeze(0)  # (B, n_freqs, D)

        # (d) IDFT para volver al dominio temporal
        y = torch.fft.irfft(X_filtered, n=L, dim=1)  # (B, L, D)
        return y


class Fusion(nn.Module):
    """
    Fusión ponderada z_t = alpha ⊙ x_temporal + beta ⊙ x_espectral
    con alpha, beta ∈ R^D aprendibles (Bloque 1.4).
    """

    def __init__(self, d_model: int):
        super().__init__()
        # Inicialización en 0.5: balance simétrico inicial entre las dos ramas
        self.alpha = nn.Parameter(torch.ones(d_model) * 0.5)
        self.beta = nn.Parameter(torch.ones(d_model) * 0.5)

    def forward(self, x_temporal: torch.Tensor, x_spectral: torch.Tensor) -> torch.Tensor:
        """x_temporal, x_spectral: (B, L, D)"""
        return self.alpha * x_temporal + self.beta * x_spectral


class AnomalyDetector(nn.Module):
    """
    Arquitectura completa (Bloque 1.5):
      input_proj -> [TemporalBlock x n || SpectralBlock] -> Fusion -> GAP -> classifier

    La rama temporal y la espectral operan en PARALELO sobre la misma proyección
    de entrada, luego se fusionan.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        d_state: int = 16,
        seq_len: int = 32,
        n_temporal_blocks: int = 2,
        top_k: int = 8,
        n_classes: int = 2,
    ):
        super().__init__()
        self.config = dict(
            input_dim=input_dim,
            d_model=d_model,
            d_state=d_state,
            seq_len=seq_len,
            n_temporal_blocks=n_temporal_blocks,
            top_k=top_k,
            n_classes=n_classes,
        )

        # Proyección de entrada: input_dim -> d_model
        self.input_proj = nn.Linear(input_dim, d_model)

        # Rama temporal: apilar n TemporalBlocks
        self.temporal_blocks = nn.ModuleList(
            [TemporalBlock(d_model, d_state) for _ in range(n_temporal_blocks)]
        )

        # Rama espectral (en paralelo con la temporal)
        self.spectral_block = SpectralBlock(d_model, seq_len, top_k)

        # Fusión ponderada
        self.fusion = Fusion(d_model)

        # Cabeza de clasificación binaria
        self.norm_out = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, seq_len, input_dim)
        Returns:
            logits: (B, n_classes)
        """
        # Proyección de entrada
        h = self.input_proj(x)               # (B, L, d_model)

        # Rama temporal (secuencial sobre bloques)
        h_temporal = h
        for block in self.temporal_blocks:
            h_temporal = block(h_temporal)   # (B, L, d_model)

        # Rama espectral (opera sobre la misma h)
        h_spectral = self.spectral_block(h)  # (B, L, d_model)

        # Fusión ponderada
        z = self.fusion(h_temporal, h_spectral)  # (B, L, d_model)

        # Global average pooling sobre el eje temporal
        z = z.mean(dim=1)                    # (B, d_model)

        # Clasificación
        z = self.norm_out(z)
        return self.classifier(z)            # (B, 2)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Devuelve P(anomalía) para cada muestra."""
        self.eval()
        with torch.no_grad():
            logits = self(x)
            probs = F.softmax(logits, dim=-1)
        return probs[:, 1]

    def save(self, path: str) -> None:
        torch.save({"model_state_dict": self.state_dict(), "model_config": self.config}, path)

    @classmethod
    def load(cls, path: str) -> "AnomalyDetector":
        ckpt = torch.load(path, map_location="cpu")
        model = cls(**ckpt["model_config"])
        model.load_state_dict(ckpt["model_state_dict"])
        return model
