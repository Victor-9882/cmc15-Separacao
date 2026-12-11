"""NMF com divergência de Kullback-Leibler, implementada do zero (NumPy).

Fatoração V ≈ W H com V (F, N) ≥ 0, W (F, K) ≥ 0 (dicionário: cada coluna é
um "espectro típico") e H (K, N) ≥ 0 (ativações de cada coluna ao longo do
tempo). Usamos as regras multiplicativas de Lee & Seung (2001), que garantem
que a divergência KL não cresce a cada atualização.

Separação supervisionada: aprendemos um dicionário W_v com espectros só de voz
e outro W_a só de acompanhamento. Na mixtura, fixamos W = [W_v | W_a], estimamos
só H e montamos uma máscara de Wiener M_v = (W_v H_v) / (W H).
"""

import numpy as np

EPS = 1e-10  # evita divisões por zero e log(0)


def kl_divergence(V: np.ndarray, WH: np.ndarray, eps: float = EPS) -> float:
    """Divergência KL generalizada D(V || WH) = Σ [V log(V / WH) - V + WH].

    Entrada:
        V, WH: matrizes não negativas de mesmo formato (F, N).
    Saída:
        escalar float ≥ 0 (zero só se V == WH). Entradas V = 0 contribuem só com WH
        (convenção 0 log 0 = 0).
    """
    WH = WH + eps
    # np.where evita calcular log(0) quando V = 0 (o termo vale 0 nesse caso).
    log_term = np.where(V > 0, V * np.log(np.maximum(V, eps) / WH), 0.0)
    return float(np.sum(log_term - V + WH))


def nmf_kl(V: np.ndarray, K: int, iters: int, W: np.ndarray = None, update_W: bool = True,
           seed: int = 0, eps: float = EPS, track_history: bool = True):
    """NMF-KL com regras multiplicativas de Lee & Seung.

    Atualizações (⊙ e / elemento a elemento, 1 = matriz de uns (F, N)):
        H ← H ⊙ [Wᵀ (V / WH)] / [Wᵀ 1]
        W ← W ⊙ [(V / WH) Hᵀ] / [1 Hᵀ]
    Depois de atualizar W, cada coluna de W é normalizada para somar 1 e a linha
    correspondente de H é multiplicada pelo mesmo fator: o produto WH não muda,
    mas a escala fica toda em H (evita ambiguidade de escala entre W e H).

    Entrada:
        V: (F, N) não negativa (ex.: magnitude da STFT, F = 512).
        K: número de componentes (colunas de W).
        iters: número de iterações.
        W: dicionário inicial (F, K) opcional. Se dado com update_W=False, fica fixo.
        update_W: se False, só H é estimado.
        seed: semente da inicialização aleatória.
        track_history: se False, não calcula a divergência a cada iteração
            (mais rápido; usado na separação, que não precisa do histórico).
    Saída:
        (W, H, history): W (F, K), H (K, N), history lista com a divergência KL
        depois de cada iteração (comprimento iters; vazia se track_history=False).
    """
    V = np.asarray(V, dtype=np.float64)
    F, N = V.shape
    rng = np.random.default_rng(seed)
    scale = V.mean() + eps  # inicialização na escala dos dados
    if W is None:
        W = rng.uniform(0.1, 1.0, size=(F, K))
        W /= W.sum(axis=0, keepdims=True)  # colunas somando 1
    else:
        W = np.array(W, dtype=np.float64)
        K = W.shape[1]
    H = rng.uniform(0.1, 1.0, size=(K, N)) * scale * F / K

    ones = np.ones_like(V)
    history = []
    for _ in range(iters):
        # Atualização de H (sempre).
        WH = W @ H + eps
        H *= (W.T @ (V / WH)) / (W.T @ ones + eps)
        if update_W:
            # Atualização de W, com o WH recalculado depois da nova H.
            WH = W @ H + eps
            W *= ((V / WH) @ H.T) / (ones @ H.T + eps)
            # Normalização: colunas de W somam 1; a escala passa para H.
            norms = W.sum(axis=0, keepdims=True) + eps   # (1, K)
            W /= norms
            H *= norms.T                                  # (K, 1) multiplica cada linha
        if track_history:
            history.append(kl_divergence(V, W @ H, eps))
    return W, H, history


def sample_frames(mag: np.ndarray, n_frames: int, rng: np.random.Generator) -> np.ndarray:
    """Sorteia até n_frames colunas (frames) de um espectrograma, sem repetição.

    Entrada:
        mag: (F, N) magnitude de uma música.
        n_frames: quantos frames sortear. Se N < n_frames, usa todos.
    Saída:
        (F, min(N, n_frames)).
    """
    N = mag.shape[1]
    if N <= n_frames:
        return mag
    idx = np.sort(rng.choice(N, size=n_frames, replace=False))
    return mag[:, idx]


def fit_dictionaries(vocal_mags, accomp_mags, k_vocals: int, k_accomp: int, iters: int,
                     frames_per_track: int, seed: int = 0):
    """Aprende os dicionários de voz (W_v) e de acompanhamento (W_a).

    Entrada:
        vocal_mags, accomp_mags: listas de magnitudes (F, N_i), uma por música
            (já escolhidas as n_train_tracks músicas de treino).
        k_vocals, k_accomp: tamanhos dos dicionários (50 e 100 na config).
        iters: iterações da NMF.
        frames_per_track: frames sorteados por música (todos, se a música for curta).
        seed: semente do sorteio e da inicialização.
    Saída:
        (W_v (F, k_vocals), W_a (F, k_accomp), hist_v, hist_a).
    """
    rng = np.random.default_rng(seed)
    V_v = np.concatenate([sample_frames(m, frames_per_track, rng) for m in vocal_mags], axis=1)
    V_a = np.concatenate([sample_frames(m, frames_per_track, rng) for m in accomp_mags], axis=1)
    W_v, _, hist_v = nmf_kl(V_v, k_vocals, iters, seed=seed)
    W_a, _, hist_a = nmf_kl(V_a, k_accomp, iters, seed=seed + 1)
    return W_v, W_a, hist_v, hist_a


def separate_nmf(mag_mix: np.ndarray, W_v: np.ndarray, W_a: np.ndarray, iters: int,
                 seed: int = 0, eps: float = EPS) -> np.ndarray:
    """Máscara de Wiener da voz por NMF supervisionada.

    Fixa W = [W_v | W_a], estima só H para a mixtura e calcula
    M_v = (W_v H_v) / (W H + eps).

    Entrada:
        mag_mix: (F, N) magnitude da mixtura.
        W_v (F, K_v), W_a (F, K_a): dicionários aprendidos.
        iters: iterações (só H é atualizado).
    Saída:
        M_v: (F, N) máscara da voz, valores em [0, 1].
    """
    W = np.concatenate([W_v, W_a], axis=1)  # (F, K_v + K_a)
    _, H, _ = nmf_kl(mag_mix, W.shape[1], iters, W=W, update_W=False, seed=seed, eps=eps,
                     track_history=False)
    K_v = W_v.shape[1]
    V_v = W_v @ H[:K_v]      # parte da voz:  (F, N)
    V_all = W @ H            # modelo inteiro: (F, N)
    return (V_v / (V_all + eps)).astype(np.float32)
