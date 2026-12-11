"""Inferência numa música inteira, para todos os métodos.

Todos os métodos estimam uma máscara da voz M (512, frames), aplicam-na à
magnitude da mixtura e reconstroem com a fase da mixtura:
    vocals_est = istft(M ⊙ |X|, fase de X, length = len(mix))
    accomp_est = mix - vocals_est
"""

from pathlib import Path

import numpy as np
import torch

from src.config import PATCH_FRAMES
from src.nmf import separate_nmf
from src.oracle import irm
from src.tf import istft, stft
from src.unet import build_unet, normalize


def load_unet(checkpoint, device="cpu"):
    """Carrega a U-Net de um checkpoint salvo por scripts/train_unet.py.

    Entrada:
        checkpoint: caminho do .pt (ex.: checkpoints/unet_best.pt).
        device: 'cpu' ou 'cuda'.
    Saída:
        modelo em modo eval (BatchNorm com estatísticas do treino, sem dropout).
    """
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = build_unet(ckpt["model_cfg"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def load_nmf(path):
    """Carrega os dicionários salvos por scripts/fit_nmf.py.

    Saída:
        (W_v (512, K_v), W_a (512, K_a), iters_test).
    """
    d = np.load(path)
    return d["W_v"].astype(np.float64), d["W_a"].astype(np.float64), int(d["iters_test"])


@torch.no_grad()
def unet_mask(model, mag: torch.Tensor, overlap: bool = False, batch_size: int = 8) -> torch.Tensor:
    """Máscara da U-Net para um espectrograma de qualquer duração.

    Passos: completa com zeros até um múltiplo de 128 frames, corta em blocos
    de 128 frames, normaliza cada bloco pelo próprio máximo, roda a rede e
    costura as máscaras. Com overlap=True, os blocos andam de 64 em 64 frames
    (50% de sobreposição) e as máscaras são promediadas onde se sobrepõem.

    Entrada:
        model: U-Net em modo eval.
        mag: (512, frames) magnitude da mixtura.
        overlap: usa blocos com 50% de sobreposição.
        batch_size: quantos blocos processar de uma vez.
    Saída:
        M: (512, frames) máscara em [0, 1].
    """
    device = next(model.parameters()).device
    F, T = mag.shape
    P = PATCH_FRAMES
    hop = P // 2 if overlap else P
    # Número de blocos para cobrir T frames e comprimento total com zeros.
    n_blocks = max(1, int(np.ceil(max(T - P, 0) / hop)) + 1)
    T_pad = (n_blocks - 1) * hop + P
    padded = torch.nn.functional.pad(mag, (0, T_pad - T))         # (512, T_pad)

    starts = [i * hop for i in range(n_blocks)]
    blocks = torch.stack([padded[:, s:s + P] for s in starts])    # (n_blocks, 512, 128)
    masks = []
    for i in range(0, n_blocks, batch_size):
        x_norm, _ = normalize(blocks[i:i + batch_size].to(device))
        masks.append(model(x_norm.unsqueeze(1)).squeeze(1).cpu())  # (b, 512, 128)
    masks = torch.cat(masks)

    # Costura: soma as máscaras nas posições e divide pelo número de blocos que cobrem cada frame.
    total = torch.zeros(F, T_pad)
    count = torch.zeros(1, T_pad)
    for s, m in zip(starts, masks):
        total[:, s:s + P] += m
        count[:, s:s + P] += 1
    return (total / count)[:, :T]


def separate_track(mix_wave: np.ndarray, method: str, **kwargs):
    """Separa uma música inteira em voz e acompanhamento.

    Entrada:
        mix_wave: (amostras,) float32, mono a 8192 Hz.
        method: 'unet' | 'nmf' | 'irm'.
        kwargs por método:
            unet: model (obrigatório), overlap=False.
            nmf:  W_v, W_a (obrigatórios), iters=100.
            irm:  vocals, accomp (fontes verdadeiras, obrigatórias).
    Saída:
        (vocals_est, accomp_est): arrays (amostras,) float32, mesmo comprimento de mix_wave.
    """
    x = torch.from_numpy(np.ascontiguousarray(mix_wave, dtype=np.float32)).unsqueeze(0)
    mag, phase = stft(x)  # (1, 512, frames)

    if method == "unet":
        M = unet_mask(kwargs["model"], mag[0], overlap=kwargs.get("overlap", False)).unsqueeze(0)
    elif method == "nmf":
        M = separate_nmf(mag[0].double().numpy(), kwargs["W_v"], kwargs["W_a"], kwargs.get("iters", 100))
        M = torch.from_numpy(M).unsqueeze(0)
    elif method == "irm":
        to_t = lambda s: torch.from_numpy(np.ascontiguousarray(s, dtype=np.float32)).unsqueeze(0)
        mag_v, _ = stft(to_t(kwargs["vocals"]))
        mag_a, _ = stft(to_t(kwargs["accomp"]))
        M = irm(mag_v, mag_a)
    else:
        raise ValueError(f"método desconhecido: {method}")

    vocals_est = istft(M * mag, phase, length=len(mix_wave))[0].numpy().astype(np.float32)
    accomp_est = (np.asarray(mix_wave, dtype=np.float32) - vocals_est).astype(np.float32)
    return vocals_est, accomp_est


def default_checkpoint(name: str) -> Path:
    """Caminho padrão de um arquivo em checkpoints/ (ex.: 'unet_best.pt')."""
    return Path(__file__).resolve().parent.parent / "checkpoints" / name
