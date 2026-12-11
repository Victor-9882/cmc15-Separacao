"""Testes da STFT/ISTFT (src/tf.py). Rodar com: pytest tests/test_tf.py"""

import math

import torch

from src.config import HOP, N_BINS, N_FFT, PATCH_FRAMES, SR
from src.tf import istft, stft


def _rel_err(x: torch.Tensor, y: torch.Tensor) -> float:
    """Erro relativo ||x - y|| / ||x|| (norma L2 sobre todas as amostras)."""
    return (torch.linalg.norm(x - y) / torch.linalg.norm(x)).item()


def test_ida_e_volta_ruido_branco():
    """istft(*stft(x)) recupera x num sinal aleatório.

    Tolerância: 5% de erro relativo. O ruído branco tem a mesma energia em
    todos os bins; zerar o bin de Nyquist remove uma fração da ordem de
    1/N_FFT da energia, o que dá erro relativo da ordem de sqrt(1/1024) ≈ 3%.
    Medido: 3,9% (semente 0). O teste seguinte mostra que, sem conteúdo perto
    de Nyquist, a reconstrução é praticamente exata.
    """
    torch.manual_seed(0)
    x = torch.randn(2, 5 * SR)  # 2 sinais de 5 s
    y = istft(*stft(x), length=x.shape[-1])
    assert y.shape == x.shape
    assert _rel_err(x, y) < 0.05


def test_ida_e_volta_sinal_sem_nyquist():
    """Num sinal sem energia perto de 4096 Hz, zerar Nyquist quase não importa.

    Longe das pontas o erro é desprezível (medido: 1,6e-6). Nas pontas, a
    extensão por reflexão (center=True) cria uma quina que espalha energia
    por todas as frequências, inclusive Nyquist; por isso o erro no sinal
    inteiro é maior (medido: 2,9e-4), mas ainda pequeno.
    """
    t = torch.arange(3 * SR) / SR
    x = (torch.sin(2 * math.pi * 220 * t)
         + 0.5 * torch.sin(2 * math.pi * 1000 * t)
         + 0.25 * torch.sin(2 * math.pi * 3000 * t)).unsqueeze(0)
    y = istft(*stft(x), length=x.shape[-1])
    meio = slice(N_FFT, -N_FFT)  # descarta uma janela em cada ponta
    assert _rel_err(x[:, meio], y[:, meio]) < 1e-5
    assert _rel_err(x, y) < 1e-3


def test_formato_e_numero_de_frames():
    """127 * HOP amostras -> exatamente 128 frames (center=True: 1 + n // HOP)."""
    x = torch.randn(3, (PATCH_FRAMES - 1) * HOP)
    mag, phase = stft(x)
    assert mag.shape == (3, N_BINS, PATCH_FRAMES)
    assert phase.shape == mag.shape
    assert N_BINS == 512 and PATCH_FRAMES == 128


def test_istft_respeita_length():
    """A saída tem exatamente `length` amostras, mesmo sem ser múltiplo de HOP."""
    n = 10_001
    x = torch.randn(1, n)
    y = istft(*stft(x), length=n)
    assert y.shape == (1, n)


def test_final_do_sinal_e_reconstruido():
    """Comprimento que não é múltiplo de HOP: as últimas amostras não podem virar zero."""
    import warnings

    t = torch.arange(10_001) / SR
    x = torch.sin(2 * math.pi * 300 * t).unsqueeze(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # o torch avisa quando completa a saída com zeros
        y = istft(*stft(x), length=x.shape[-1])
    cauda = slice(-200, None)
    assert _rel_err(x[:, cauda], y[:, cauda]) < 1e-3


def test_pico_seno_440hz():
    """Um seno de 440 Hz tem pico no bin round(440 / (SR / N_FFT)) = 55."""
    t = torch.arange(2 * SR) / SR
    x = torch.sin(2 * math.pi * 440 * t).unsqueeze(0)
    mag, _ = stft(x)
    bin_esperado = round(440 / (SR / N_FFT))
    assert bin_esperado == 55
    # Média sobre os frames -> espectro (512,); o argmax é o bin do pico.
    assert mag[0].mean(dim=-1).argmax().item() == bin_esperado
