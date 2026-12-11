"""Testes da U-Net (src/unet.py). Rodar com: pytest tests/test_unet.py"""

import pytest
import torch

from src.config import load_config
from src.unet import UNet, build_unet, count_parameters

SHAPE = (2, 1, 512, 128)  # (batch, canal, freq, tempo)


@pytest.mark.parametrize("use_skips", [True, False])
def test_formato_e_intervalo(use_skips):
    torch.manual_seed(0)
    model = UNet(use_skips=use_skips).eval()
    with torch.no_grad():
        y = model(torch.rand(SHAPE))
    assert y.shape == SHAPE
    assert y.min() >= 0 and y.max() <= 1


@pytest.mark.parametrize("use_skips", [True, False])
def test_forward_backward(use_skips):
    torch.manual_seed(0)
    model = UNet(use_skips=use_skips).train()
    x = torch.rand(SHAPE)
    loss = (model(x) * x - 0.5 * x).abs().mean()
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads)
    # A primeira camada recebe gradiente (o sinal passa pela rede inteira).
    assert model.encoder[0][0].weight.grad.abs().sum() > 0


def test_build_from_config_e_parametros():
    cfg = load_config()["model"]
    with_skips = build_unet(cfg)
    no_skips = build_unet(cfg, use_skips=False)
    n_with, n_without = count_parameters(with_skips), count_parameters(no_skips)
    # Da ordem de 10 M de parâmetros (plano, Fase 8); sem skips tem menos (decoder mais estreito).
    assert 9e6 < n_with < 11e6, n_with
    assert n_without < n_with


def test_tamanhos_intermediarios():
    """Confere a tabela do plano: e1 256x64 ... e6 8x2."""
    model = UNet().eval()
    h = torch.rand(1, 1, 512, 128)
    expected = [(16, 256, 64), (32, 128, 32), (64, 64, 16), (128, 32, 8), (256, 16, 4), (512, 8, 2)]
    with torch.no_grad():
        for block, exp in zip(model.encoder, expected):
            h = block(h)
            assert tuple(h.shape[1:]) == exp
