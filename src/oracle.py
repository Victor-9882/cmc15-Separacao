"""Máscara de razão ideal (IRM): oráculo que usa as fontes verdadeiras.

Serve de teto teórico para métodos que estimam uma máscara de magnitude e
reaproveitam a fase da mixtura (U-Net e NMF): mesmo com a "máscara perfeita"
a fase continua sendo a da mixtura.
"""

import numpy as np
import torch

from src.tf import istft, stft


def irm(mag_vocals, mag_accomp, eps: float = 1e-8):
    """Máscara de razão ideal da voz: M = |V| / (|V| + |A| + eps).

    Entrada:
        mag_vocals, mag_accomp: magnitudes da STFT (mesmo formato, ex.:
            (batch, 512, frames)); tensores torch ou arrays numpy.
        eps: evita divisão por zero em regiões silenciosas.
    Saída:
        M, mesmo formato e tipo da entrada, valores em [0, 1).
    """
    return mag_vocals / (mag_vocals + mag_accomp + eps)


def separate_oracle(mix: np.ndarray, vocals: np.ndarray, accomp: np.ndarray, eps: float = 1e-8):
    """Separa a mixtura com a IRM calculada a partir das fontes verdadeiras.

    Entrada:
        mix, vocals, accomp: formas de onda (amostras,) float32, mix = vocals + accomp.
    Saída:
        (vocals_est, accomp_est): arrays (amostras,) float32, com
        vocals_est = istft(M * |X|, fase de X) e accomp_est = mix - vocals_est.
    """
    to_t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
    mag_x, phase_x = stft(to_t(mix))       # (1, 512, frames)
    mag_v, _ = stft(to_t(vocals))
    mag_a, _ = stft(to_t(accomp))
    M = irm(mag_v, mag_a, eps)
    vocals_est = istft(M * mag_x, phase_x, length=len(mix))[0].numpy()
    return vocals_est, (mix - vocals_est).astype(np.float32)
