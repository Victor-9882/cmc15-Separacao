"""Testes de src/audio_io.py (extra, não exigido pelo plano). Rodar com: pytest tests/test_audio_io.py"""

import numpy as np

from src.audio_io import load_wav, resample, save_wav, to_mono


def test_to_mono_media_dos_canais():
    x = np.stack([np.ones(100), 3 * np.ones(100)], axis=1)  # (100, 2)
    y = to_mono(x)
    assert y.shape == (100,)
    assert y.dtype == np.float32
    assert np.allclose(y, 2.0)


def test_to_mono_sinal_ja_mono():
    x = np.arange(10, dtype=np.float32)
    assert np.array_equal(to_mono(x), x)


def test_resample_comprimento():
    x = np.random.default_rng(0).standard_normal(44100).astype(np.float32)  # 1 s a 44,1 kHz
    y = resample(x, 44100, 8192)
    assert y.shape == (8192,)
    assert y.dtype == np.float32


def test_save_load_ida_e_volta(tmp_path):
    """Grava estéreo a 16 kHz, lê com load_wav a 8192 Hz: vira mono reamostrado."""
    import soundfile as sf

    sr_in = 16000
    t = np.arange(sr_in) / sr_in
    estereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], axis=1)
    sf.write(tmp_path / "in.wav", estereo.astype(np.float32), sr_in, subtype="FLOAT")

    y = load_wav(tmp_path / "in.wav", 8192)
    assert y.shape == (8192,)

    save_wav(tmp_path / "sub" / "out.wav", y, 8192)  # cria a subpasta
    z = load_wav(tmp_path / "sub" / "out.wav", 8192)
    assert np.allclose(y, z)  # FLOAT: sem perda
