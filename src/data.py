"""Dataset PyTorch de recortes de áudio para treinar a U-Net.

Cada exemplo é um recorte de L = (PATCH_FRAMES - 1) * HOP = 97 536 amostras
(~11,9 s a 8192 Hz), que a STFT transforma em exatamente 128 frames. O dataset
devolve formas de onda; a STFT é calculada no laço de treino (na GPU).
"""

import random
from pathlib import Path

import numpy as np
import torch

from src.config import HOP, PATCH_FRAMES

# Comprimento do recorte em amostras: 127 saltos -> 128 frames com center=True.
CROP_LEN = (PATCH_FRAMES - 1) * HOP


def load_split(root, split: str):
    """Carrega todas as músicas de um split na memória.

    Entrada:
        root: pasta gerada por scripts/prepare_data.py (ex.: data/processed).
        split: 'train', 'valid' ou 'test'.
    Saída:
        lista de dicts {name, mix, vocals, accomp}, arrays float32 (amostras,).
    """
    files = sorted(Path(root, split).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"nenhum .npz em {Path(root, split)}; rode scripts/prepare_data.py")
    tracks = []
    for f in files:
        with np.load(f) as d:
            tracks.append({
                "name": f.stem,
                "mix": d["mix"].astype(np.float32),
                "vocals": d["vocals"].astype(np.float32),
                "accomp": d["accomp"].astype(np.float32),
            })
    return tracks


def pad_to(x: np.ndarray, n: int) -> np.ndarray:
    """Completa x com zeros no fim até ter pelo menos n amostras.

    Necessário para músicas mais curtas que o recorte (os trechos de 7 s do
    MUSDB têm ~57 000 amostras, menos que as 97 536 do recorte).
    """
    if len(x) >= n:
        return x
    return np.pad(x, (0, n - len(x)))


class SeparationDataset(torch.utils.data.Dataset):
    """Recortes (mix, vocals) para treino ou validação.

    Treino (train=True): cada __getitem__ sorteia uma música (uniforme), um
    início (uniforme) e ganhos aleatórios em dB para voz e acompanhamento, e
    remixa: mix = g_v * vocals + g_a * accomp. O alvo devolvido é g_v * vocals
    (a voz que de fato está na mixtura). O índice pedido é ignorado.

    Validação (train=False): recortes determinísticos, não sobrepostos, que
    cobrem cada música do início ao fim (sem ganho, sem sorteio). Assim a perda
    de validação é comparável entre avaliações.

    Entrada do construtor:
        root, split: onde estão os .npz (ver load_split).
        train: modo de treino (aleatório) ou validação (determinístico).
        samples_per_epoch: valor de __len__ no treino (recortes por "época").
        gain_db: intervalo (min, max) do ganho aleatório em dB, ou None.
        swap_prob: probabilidade de usar o acompanhamento de outra música.
        tracks: lista já carregada (opcional; evita ler o disco de novo).
    Saída de __getitem__:
        (mix, vocals): tensores float32 (CROP_LEN,).
    """

    def __init__(self, root=None, split="train", train=True, samples_per_epoch=2000,
                 gain_db=(-3.0, 3.0), swap_prob=0.0, tracks=None):
        self.tracks = tracks if tracks is not None else load_split(root, split)
        self.train = train
        self.samples_per_epoch = samples_per_epoch
        self.gain_db = gain_db
        self.swap_prob = swap_prob
        # Músicas curtas viram exatamente CROP_LEN amostras (zeros no fim).
        for t in self.tracks:
            if train:
                # No treino a mixtura é remontada (g_v * vocals + g_a * accomp):
                # a 'mix' guardada não é usada, e descartá-la economiza 1/3 da memória.
                t.pop("mix", None)
            for k in ("mix", "vocals", "accomp"):
                if k in t:
                    t[k] = pad_to(t[k], CROP_LEN)
        if not train:
            # Lista fixa de (música, início): recortes consecutivos sem sobreposição.
            self.val_crops = [
                (i, start)
                for i, t in enumerate(self.tracks)
                for start in range(0, len(t["mix"]) - CROP_LEN + 1, CROP_LEN)
            ]

    def __len__(self):
        return self.samples_per_epoch if self.train else len(self.val_crops)

    def make_example(self, track_idx, start, g_v=1.0, g_a=1.0, accomp_track_idx=None, accomp_start=None):
        """Monta um exemplo a partir de parâmetros explícitos (usado nos testes).

        Entrada:
            track_idx, start: música e amostra inicial da voz.
            g_v, g_a: ganhos lineares da voz e do acompanhamento.
            accomp_track_idx, accomp_start: de onde vem o acompanhamento
                (por padrão, da mesma música e posição da voz).
        Saída:
            (mix, vocals) tensores float32 (CROP_LEN,), com
            mix = g_v * vocals_orig + g_a * accomp_orig e vocals = g_v * vocals_orig.
        """
        if accomp_track_idx is None:
            accomp_track_idx, accomp_start = track_idx, start
        v = self.tracks[track_idx]["vocals"][start:start + CROP_LEN]
        a = self.tracks[accomp_track_idx]["accomp"][accomp_start:accomp_start + CROP_LEN]
        vocals = g_v * v
        mix = vocals + g_a * a
        return torch.from_numpy(mix.astype(np.float32)), torch.from_numpy(vocals.astype(np.float32))

    def _random_start(self, track_idx):
        n = len(self.tracks[track_idx]["vocals"])
        return random.randint(0, n - CROP_LEN)  # inclusivo nos dois lados

    def __getitem__(self, idx):
        if not self.train:
            i, start = self.val_crops[idx]
            v = self.tracks[i]["vocals"][start:start + CROP_LEN]
            m = self.tracks[i]["mix"][start:start + CROP_LEN]
            return torch.from_numpy(m.copy()), torch.from_numpy(v.copy())

        # Usa o módulo `random` do Python: o DataLoader semeia `random` de forma
        # diferente em cada worker (a partir da semente do torch), então os
        # workers não repetem os mesmos recortes e o treino fica reprodutível.
        i = random.randrange(len(self.tracks))
        start = self._random_start(i)
        g_v = g_a = 1.0
        if self.gain_db is not None:
            lo, hi = self.gain_db
            g_v = 10 ** (random.uniform(lo, hi) / 20)  # dB -> fator linear de amplitude
            g_a = 10 ** (random.uniform(lo, hi) / 20)
        j, start_a = None, None
        if self.swap_prob > 0 and len(self.tracks) > 1 and random.random() < self.swap_prob:
            j = random.choice([k for k in range(len(self.tracks)) if k != i])
            start_a = self._random_start(j)
        return self.make_example(i, start, g_v, g_a, j, start_a)
