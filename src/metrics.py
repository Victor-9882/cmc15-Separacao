"""Métricas BSS Eval v4 (SDR, SIR, SAR) via museval, com agregação por mediana.

Convenção do SiSEC 2018 / MUSDB18: as métricas são calculadas em janelas de
1 s sem sobreposição; o valor da música é a mediana sobre as janelas; o valor
de um método é a mediana sobre as músicas.
"""

import warnings

import numpy as np

SOURCES = ("vocals", "accomp")


def evaluate_track(refs: np.ndarray, ests: np.ndarray, sr: int) -> dict:
    """Avalia as estimativas de uma música.

    Entrada:
        refs, ests: (n_fontes, amostras) float, mono. Ordem das fontes:
            (voz, acompanhamento). O museval espera (n_fontes, amostras, canais),
            então acrescentamos um eixo de canal de tamanho 1.
        sr: taxa de amostragem (janelas de win = hop = sr amostras = 1 s).
    Saída:
        dict {fonte: {'SDR', 'SIR', 'SAR', 'n_windows'}} com a mediana sobre as
        janelas válidas. Janelas em que a referência é silenciosa saem como NaN
        do museval e são ignoradas (np.nanmedian), como no museval. Se todas as
        janelas forem NaN, o valor fica NaN.
    """
    import museval

    refs = np.asarray(refs, dtype=np.float64)[..., None]  # (n_fontes, amostras, 1)
    ests = np.asarray(ests, dtype=np.float64)[..., None]
    SDR, _ISR, SIR, SAR = museval.evaluate(refs, ests, win=sr, hop=sr)  # cada um (n_fontes, n_janelas)

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # "All-NaN slice" quando a fonte é toda silenciosa
        for i, name in enumerate(SOURCES[: len(refs)]):
            out[name] = {
                "SDR": float(np.nanmedian(SDR[i])),
                "SIR": float(np.nanmedian(SIR[i])),
                "SAR": float(np.nanmedian(SAR[i])),
                "n_windows": int(np.sum(~np.isnan(SDR[i]))),
            }
    return out
