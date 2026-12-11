"""Testes do dataset (src/data.py). Rodar com: pytest tests/test_data.py"""

import random

import numpy as np
import torch

from src.config import N_BINS, PATCH_FRAMES, SR
from src.data import CROP_LEN, SeparationDataset
from src.tf import stft


def _fake_root(tmp_path, durations_s=(20.0, 7.0, 15.0), split="train"):
    """Cria .npz sintéticos (ruído) no formato do prepare_data.py."""
    rng = np.random.default_rng(0)
    (tmp_path / split).mkdir(parents=True, exist_ok=True)
    for k, d in enumerate(durations_s):
        n = int(d * SR)
        v = rng.standard_normal(n).astype(np.float32) * 0.1
        a = rng.standard_normal(n).astype(np.float32) * 0.1
        np.savez(tmp_path / split / f"musica{k}.npz", mix=v + a, vocals=v, accomp=a)
    return tmp_path


def test_crop_len():
    assert CROP_LEN == (PATCH_FRAMES - 1) * 768 == 97_536


def test_formato_e_128_frames(tmp_path):
    ds = SeparationDataset(_fake_root(tmp_path), "train", train=True, samples_per_epoch=10)
    random.seed(0)
    mix, vocals = ds[0]
    assert mix.shape == vocals.shape == (CROP_LEN,)
    assert mix.dtype == torch.float32
    mag, _ = stft(mix.unsqueeze(0))
    assert mag.shape == (1, N_BINS, PATCH_FRAMES)
    assert len(ds) == 10


def test_musica_curta_e_completada_com_zeros(tmp_path):
    """Um trecho de 7 s (< 11,9 s) vira um recorte com zeros no fim."""
    ds = SeparationDataset(_fake_root(tmp_path, (7.0,)), "train", train=True)
    mix, _ = ds.make_example(0, 0)
    n = int(7.0 * SR)
    assert mix.shape == (CROP_LEN,)
    assert torch.all(mix[n:] == 0)
    assert torch.any(mix[:n] != 0)


def test_aumento_mantem_relacao_da_mixtura(tmp_path):
    """mix == g_v * vocals_orig + g_a * accomp_orig e o alvo é g_v * vocals_orig."""
    ds = SeparationDataset(_fake_root(tmp_path), "train", train=True)
    g_v, g_a, start = 1.3, 0.8, 1234
    mix, vocals = ds.make_example(0, start, g_v, g_a)
    v = torch.from_numpy(ds.tracks[0]["vocals"][start:start + CROP_LEN])
    a = torch.from_numpy(ds.tracks[0]["accomp"][start:start + CROP_LEN])
    assert torch.allclose(vocals, g_v * v, atol=1e-6)
    assert torch.allclose(mix, g_v * v + g_a * a, atol=1e-6)


def test_ganho_aleatorio_dentro_do_intervalo(tmp_path):
    """Com acompanhamento nulo, mix == vocals e |vocals| / |orig| fica em [-3, 3] dB."""
    root = tmp_path
    (root / "train").mkdir()
    v = np.random.default_rng(1).standard_normal(20 * SR).astype(np.float32)
    np.savez(root / "train" / "x.npz", mix=v, vocals=v, accomp=np.zeros_like(v))
    ds = SeparationDataset(root, "train", train=True, gain_db=(-3, 3))
    random.seed(0)
    for _ in range(20):
        mix, vocals = ds[0]
        assert torch.allclose(mix, vocals)
        # Acha o recorte original por correlação não é necessário: compara normas RMS,
        # pois o sinal é estacionário (ruído branco), a razão é ~g_v.
        g = (vocals.pow(2).mean().sqrt() / float(np.sqrt((v ** 2).mean()))).item()
        g_db = 20 * np.log10(g)
        assert -3.2 < g_db < 3.2


def test_validacao_deterministica(tmp_path):
    ds = SeparationDataset(_fake_root(tmp_path, split="valid"), "valid", train=False)
    # 20 s -> 1 recorte de 11,9 s; 7 s -> 1 (completado); 15 s -> 1.
    assert len(ds) == 3
    a = [ds[i] for i in range(len(ds))]
    b = [ds[i] for i in range(len(ds))]
    for (m1, v1), (m2, v2) in zip(a, b):
        assert torch.equal(m1, m2) and torch.equal(v1, v2)
