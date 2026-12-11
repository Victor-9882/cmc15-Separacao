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

Saída:
    results/estimates/openunmix/{nome}.npz   com vocals e accomp (float32, 8192 Hz mono)

Uso:
    python scripts/run_openunmix.py --root /caminho/musdb18
    python scripts/run_openunmix.py            # trechos de 7 s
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="MUSDB18 completo (sem ela: trechos de 7 s)")
    p.add_argument("--is-wav", action="store_true")
    p.add_argument("--out", default="results/estimates/openunmix")
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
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
        with torch.no_grad():
            est = separator(audio)[0].cpu().numpy()  # (n_alvos, 2, amostras)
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
