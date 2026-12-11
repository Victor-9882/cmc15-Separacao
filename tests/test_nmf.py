"""Testes da NMF-KL (src/nmf.py) e da IRM (src/oracle.py). Rodar com: pytest tests/test_nmf.py"""

import numpy as np

from src.nmf import fit_dictionaries, kl_divergence, nmf_kl, separate_nmf
from src.oracle import irm, separate_oracle


def _synthetic(F=40, N=60, K=5, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.uniform(0, 1, (F, K))
    H = rng.uniform(0, 1, (K, N))
    return W @ H


def test_kl_nao_crescente():
    """Propriedade teórica das regras multiplicativas: D(V||WH) não cresce."""
    V = np.abs(np.random.default_rng(1).standard_normal((64, 100)))  # dado "qualquer"
    _, _, hist = nmf_kl(V, K=8, iters=200, seed=0)
    diffs = np.diff(hist)
    # Tolerância relativa mínima só para ruído de ponto flutuante.
    assert np.all(diffs <= 1e-9 * np.abs(hist[:-1])), f"maior aumento: {diffs.max()}"


def test_kl_nao_crescente_com_W_fixo():
    """Também com W fixo (caso da separação): só H é atualizado."""
    V = _synthetic()
    W0 = np.random.default_rng(2).uniform(0.1, 1, (V.shape[0], 6))
    _, _, hist = nmf_kl(V, K=6, iters=100, W=W0, update_W=False)
    assert np.all(np.diff(hist) <= 1e-9 * np.abs(np.array(hist[:-1])))


def test_nao_negatividade():
    V = np.abs(np.random.default_rng(3).standard_normal((32, 50)))
    W, H, _ = nmf_kl(V, K=4, iters=50)
    assert np.all(W >= 0) and np.all(H >= 0)
    assert np.allclose(W.sum(axis=0), 1.0)  # colunas normalizadas


def test_reconstrucao_sintetica():
    """V = W_true H_true com K conhecido: a reconstrução fica muito próxima."""
    V = _synthetic(K=5)
    W, H, hist = nmf_kl(V, K=5, iters=1000, seed=0)
    rel = np.linalg.norm(V - W @ H) / np.linalg.norm(V)
    assert rel < 0.02, rel
    assert hist[-1] < 1e-2 * hist[0]


def test_kl_zero_quando_igual():
    V = _synthetic()
    assert abs(kl_divergence(V, V)) < 1e-6


def test_separate_nmf_mascara_em_0_1():
    rng = np.random.default_rng(4)
    W_v, W_a, _, _ = fit_dictionaries([np.abs(rng.standard_normal((32, 80)))],
                                      [np.abs(rng.standard_normal((32, 80)))],
                                      k_vocals=3, k_accomp=4, iters=20, frames_per_track=50)
    assert W_v.shape == (32, 3) and W_a.shape == (32, 4)
    M = separate_nmf(np.abs(rng.standard_normal((32, 30))), W_v, W_a, iters=20)
    assert M.shape == (32, 30)
    assert M.min() >= 0 and M.max() <= 1


def test_irm_soma_e_separacao_oracle():
    rng = np.random.default_rng(5)
    mv, ma = np.abs(rng.standard_normal((8, 9))), np.abs(rng.standard_normal((8, 9)))
    assert np.allclose(irm(mv, ma) + irm(ma, mv), 1.0, atol=1e-6)

    v = rng.standard_normal(8192 * 3).astype(np.float32)
    a = rng.standard_normal(8192 * 3).astype(np.float32)
    ve, ae = separate_oracle(v + a, v, a)
    assert ve.shape == v.shape and ae.shape == a.shape
    assert np.allclose(ve + ae, v + a, atol=1e-5)  # accomp_est = mix - vocals_est
