"""Testes da inferência numa música inteira (src/separate.py)."""

import numpy as np
import pytest
import torch

from src.config import SR
from src.separate import separate_track, unet_mask
from src.unet import UNet


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return UNet().eval()


@pytest.mark.parametrize("frames", [1, 100, 128, 129, 300])
@pytest.mark.parametrize("overlap", [False, True])
def test_unet_mask_qualquer_duracao(model, frames, overlap):
    mag = torch.rand(512, frames)
    M = unet_mask(model, mag, overlap=overlap)
    assert M.shape == (512, frames)
    assert M.min() >= 0 and M.max() <= 1


def test_blocos_independentes_sem_sobreposicao(model):
    """Sem sobreposição, o 1º bloco de 128 frames não depende do resto da música."""
    mag = torch.rand(512, 256)
    M_full = unet_mask(model, mag)
    M_first = unet_mask(model, mag[:, :128])
    assert torch.allclose(M_full[:, :128], M_first, atol=1e-6)


@pytest.mark.parametrize("n", [SR * 3 + 17, SR * 20])
def test_separate_track_comprimento_e_soma(model, n):
    rng = np.random.default_rng(0)
    v = rng.standard_normal(n).astype(np.float32) * 0.1
    a = rng.standard_normal(n).astype(np.float32) * 0.1
    mix = v + a
    W_v, W_a = rng.uniform(0.1, 1, (512, 3)), rng.uniform(0.1, 1, (512, 4))
    cases = {
        "unet": dict(model=model),
        "nmf": dict(W_v=W_v, W_a=W_a, iters=5),
        "irm": dict(vocals=v, accomp=a),
    }
    for method, kw in cases.items():
        ve, ae = separate_track(mix, method, **kw)
        assert ve.shape == ae.shape == mix.shape, method
        assert ve.dtype == np.float32
        assert np.allclose(ve + ae, mix, atol=1e-5), method
