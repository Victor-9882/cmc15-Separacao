"""Representação tempo-frequência: STFT e ISTFT.

Parâmetros (de configs/unet.yaml): janela de Hann com N_FFT = 1024 amostras
(125 ms a 8192 Hz, resolução de 8 Hz por bin) e salto HOP = 768 amostras.

O bin de Nyquist (o 513º) é descartado para que o eixo de frequência tenha
512 = 2^9 bins, divisível por 2^6 (a U-Net reduz pela metade 6 vezes).
"""

import torch

from src.config import HOP, N_FFT

# Janela de Hann periódica (padrão do torch), igual à do librosa/scipy.
WIN = torch.hann_window(N_FFT)


def stft(x: torch.Tensor):
    """Calcula magnitude e fase da STFT, sem o bin de Nyquist.

    Entrada:
        x: (batch, amostras) float32.
    Saída:
        (mag, phase), ambos (batch, 512, frames) float32, com
        frames = 1 + ceil(amostras / HOP). Ex.: 127 * HOP amostras -> 128 frames.

    Detalhes:
        - center=True: o sinal é estendido por reflexão de N_FFT/2 amostras em
          cada ponta, para que o 1º frame fique centrado na amostra 0.
        - Antes disso, completamos o fim com zeros até um múltiplo de HOP. Sem
          isso, a ISTFT só cobre (amostras // HOP) * HOP amostras e as últimas
          (amostras % HOP) amostras (até 94 ms) voltariam como zero.
    """
    # A janela precisa estar no mesmo dispositivo e tipo do sinal.
    win = WIN.to(device=x.device, dtype=x.dtype)
    resto = x.shape[-1] % HOP
    if resto:
        x = torch.nn.functional.pad(x, (0, HOP - resto))  # zeros no fim
    X = torch.stft(x, N_FFT, HOP, window=win, center=True, return_complex=True)
    X = X[:, :-1, :]  # (batch, 513, frames) -> (batch, 512, frames): tira Nyquist
    return X.abs(), torch.angle(X)


def istft(mag: torch.Tensor, phase: torch.Tensor, length: int) -> torch.Tensor:
    """Reconstrói a forma de onda a partir de magnitude e fase.

    Na separação, `mag` é a magnitude estimada da fonte e `phase` é a fase da
    mixtura. O bin de Nyquist volta como zero.

    Entrada:
        mag, phase: (batch, 512, frames) float32.
        length: número de amostras da saída. É obrigatório: sem ele a saída
            pode ficar mais curta que o original e quebrar a avaliação.
    Saída:
        (batch, length) float32.
    """
    win = WIN.to(device=mag.device, dtype=mag.dtype)
    X = mag * torch.exp(1j * phase)             # espectro complexo (batch, 512, frames)
    X = torch.nn.functional.pad(X, (0, 0, 0, 1))  # +1 bin no fim do eixo de freq.: Nyquist = 0
    return torch.istft(X, N_FFT, HOP, window=win, center=True, length=length)
