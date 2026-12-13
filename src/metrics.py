"""Métricas BSS Eval v4 (SDR, SIR, SAR) via museval, com agregação por mediana.

Convenção do SiSEC 2018 / MUSDB18: as métricas são calculadas em janelas de
1 s sem sobreposição; o valor da música é a mediana sobre as janelas; o valor
de um método é a mediana sobre as músicas.

Comprimento do filtro de distorção: o museval usa 512 amostras, valor pensado
para 44,1 kHz (11,6 ms). A 8192 Hz, 512 amostras cobrem 62,5 ms, e com isso o
SIR e o SAR deixam de fazer sentido nas músicas inteiras (o SDR sai maior que o
SIR em quase todas as janelas, o que a definição não permite). Por isso o
filtro é escalado para manter a mesma duração: round(512 * SR / 44100) = 95
amostras a 8192 Hz. O SDR não depende dessa escolha (conferido numa música:
idêntico com 512 e com 95 amostras).
"""

import warnings

import numpy as np

SOURCES = ("vocals", "accomp")
REF_SR = 44100        # taxa para a qual o filtro padrão do museval foi pensado
REF_FILTER_LEN = 512  # filtro padrão do museval (amostras a 44,1 kHz)


def filter_len_for(sr: int) -> int:
    """Comprimento do filtro de distorção (amostras) com a mesma duração do padrão
    do museval (512 amostras a 44,1 kHz = 11,6 ms). 8192 Hz -> 95."""
    return int(round(REF_FILTER_LEN * sr / REF_SR))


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
    from museval import metrics as bss
    from museval import pad_or_truncate

    refs = np.asarray(refs, dtype=np.float64)[..., None]  # (n_fontes, amostras, 1)
    ests = np.asarray(ests, dtype=np.float64)[..., None]
    # Mesma chamada de museval.evaluate(mode="v4") (ajuste de comprimento, filtros
    # invariantes no tempo, sem permutação), só que com o filtro escalado para sr
    # (ver docstring do módulo).
    refs, ests = pad_or_truncate(refs, ests)
    SDR, _ISR, SIR, SAR, _ = bss.bss_eval(
        refs, ests, window=sr, hop=sr, compute_permutation=False,
        filters_len=filter_len_for(sr), framewise_filters=False, bsseval_sources_version=False,
    )  # cada um (n_fontes, n_janelas)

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
