"""Gera as estimativas do Open-Unmix pré-treinado (umxhq) nas músicas de teste.

O Open-Unmix roda no áudio em resolução cheia (44,1 kHz, estéreo). Depois,
voz e acompanhamento (soma de drums + bass + other) são convertidos para mono
e reamostrados para 8192 Hz, como as referências dos outros métodos.

Entrada do modelo: a soma linear das fontes (vocals + accompaniment) a 44,1 kHz
estéreo, ou seja, a mesma mixtura que os outros métodos recebem antes da
redução para 8192 Hz mono (ver scripts/prepare_data.py: a mixtura "master" do
MUSDB difere um pouco da soma por causa da compressão AAC).

ATENÇÃO (documentado no README e nas notas): o Open-Unmix vê áudio em
resolução cheia e é avaliado depois de reduzido. A comparação é uma referência,
não uma disputa justa.

Memória: com a música inteira, o umxhq não coube nos 6 GB da GPU nem na RAM
livre (~7,5 GB) para as músicas longas. Por isso, por padrão, a música é
separada em trechos de 30 s com 2 s de sobreposição; nas sobreposições, os
trechos vizinhos são combinados com rampas lineares complementares (os pesos
somam 1). A diferença para a música inteira é a LSTM bidirecional ver no
máximo 30 s de contexto. --chunk-seconds 0 processa a música inteira.

Saída:
    results/estimates/openunmix/{nome}.npz   com vocals e accomp (float32, 8192 Hz mono)

Uso:
    python scripts/run_openunmix.py --root /caminho/musdb18
    python scripts/run_openunmix.py            # trechos de 7 s
    python scripts/run_openunmix.py --root /caminho/musdb18 --chunk-seconds 0   # música inteira
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio_io import resample, to_mono  # noqa: E402
from src.config import ROOT, SR  # noqa: E402

# Os pesos (~140 MB) são baixados uma vez para dentro do projeto, não para ~/.cache.
TORCH_HUB_DIR = ROOT / "data" / "torch_hub"


def separate_in_chunks(separator, audio: torch.Tensor, chunk: int, overlap: int) -> torch.Tensor:
    """Roda o separador em trechos sobrepostos e costura as saídas.

    Entrada:
        separator: openunmix Separator (entrada (1, canais, amostras),
            saída (1, n_alvos, canais, amostras)).
        audio: (1, canais, amostras), já no dispositivo do separador.
        chunk: amostras por trecho (0 ou >= comprimento: música inteira).
        overlap: amostras de sobreposição entre trechos vizinhos (< chunk).
    Saída:
        (n_alvos, canais, amostras) na CPU, mesmo comprimento da entrada.

    Os trechos andam de chunk - overlap amostras. Cada trecho é multiplicado por um
    peso que sobe de 0 a 1 nas primeiras `overlap` amostras (exceto o 1º trecho) e
    desce de 1 a 0 nas últimas (exceto o último). Nas sobreposições, a rampa que
    desce e a que sobe somam 1, então a soma dos trechos ponderados é a costura.
    """
    n = audio.shape[-1]
    if chunk <= 0 or n <= chunk:
        with torch.no_grad():
            return separator(audio)[0].cpu()
    step = chunk - overlap
    starts = list(range(0, n - overlap, step))   # o último trecho pode ser mais curto
    out = None
    for k, s0 in enumerate(starts):
        s1 = min(s0 + chunk, n)
        with torch.no_grad():
            est = separator(audio[..., s0:s1])[0].cpu()   # (n_alvos, canais, s1 - s0)
        L = s1 - s0
        w = torch.ones(L)
        ov = min(overlap, L)
        if k > 0:                    # rampa de subida na sobreposição com o trecho anterior
            w[:ov] = torch.linspace(0, 1, ov + 2)[1:-1]
        if k < len(starts) - 1:      # rampa de descida na sobreposição com o próximo
            w[-ov:] = torch.linspace(1, 0, ov + 2)[1:-1]
        if out is None:
            out = torch.zeros(est.shape[0], est.shape[1], n)
        out[..., s0:s1] += est * w
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="MUSDB18 completo (sem ela: trechos de 7 s)")
    p.add_argument("--is-wav", action="store_true")
    p.add_argument("--out", default="results/estimates/openunmix")
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--chunk-seconds", type=float, default=30.0,
                   help="duração dos trechos (0 = música inteira; ver docstring)")
    p.add_argument("--overlap-seconds", type=float, default=2.0)
    args = p.parse_args()

    import openunmix

    sys.path.insert(0, str(ROOT / "scripts"))
    from prepare_data import open_db

    torch.manual_seed(0)
    torch.hub.set_dir(str(TORCH_HUB_DIR))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    separator = openunmix.umxhq(targets=["vocals", "drums", "bass", "other"], device=device)
    separator.freeze()
    targets = list(separator.target_models.keys())

    db = open_db(args.root, "test", None, args.is_wav)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(db.tracks)} músicas de teste | dispositivo: {device} | alvos: {targets}")

    t0 = time.time()
    for i, track in enumerate(db.tracks):
        path = out / f"{track.name}.npz"
        if path.exists() and not args.overwrite:
            continue
        t = time.time()
        # Mixtura linear estéreo a 44,1 kHz: (amostras, 2) -> (1, 2, amostras).
        mix = (track.targets["vocals"].audio + track.targets["accompaniment"].audio).astype(np.float32)
        audio = torch.from_numpy(mix.T.copy()).unsqueeze(0).to(device)
        chunk = int(args.chunk_seconds * track.rate)
        overlap = int(args.overlap_seconds * track.rate)
        est = separate_in_chunks(separator, audio, chunk, overlap).numpy()  # (n_alvos, 2, amostras)
        vocals = est[targets.index("vocals")]                                   # (2, amostras)
        accomp = sum(est[targets.index(k)] for k in ("drums", "bass", "other"))
        # Mono e 8192 Hz, exatamente como em prepare_data.py.
        vocals = resample(to_mono(vocals.T), track.rate, SR)
        accomp = resample(to_mono(accomp.T), track.rate, SR)
        np.savez(path, vocals=vocals, accomp=accomp)
        print(f"  {i + 1:3d}/{len(db.tracks)} {track.name} ({time.time() - t:.1f} s)")
    print(f"Pronto em {time.time() - t0:.0f} s. Estimativas em {out}/")


if __name__ == "__main__":
    main()
