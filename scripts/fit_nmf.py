"""Aprende os dicionários da NMF supervisionada (W_v e W_a) e salva em disco.

Sorteia `n_train_tracks` músicas do split de treino (semente fixa), calcula a
magnitude da STFT da voz e do acompanhamento de cada uma, sorteia
`frames_per_track` frames por música e roda a NMF-KL separadamente para voz
(k_vocals componentes) e acompanhamento (k_accomp componentes).

Saída:
    checkpoints/nmf_dicts.npz   W_v (512, k_v), W_a (512, k_a) e metadados
    results/nmf_history.csv     divergência KL por iteração (voz e acompanhamento)

Uso:
    python scripts/fit_nmf.py --data data/processed
"""

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.data import load_split  # noqa: E402
from src.nmf import fit_dictionaries  # noqa: E402
from src.tf import stft  # noqa: E402


def magnitude(x: np.ndarray) -> np.ndarray:
    """Magnitude da STFT de um sinal mono: (amostras,) -> (512, frames) float64."""
    mag, _ = stft(torch.from_numpy(x).unsqueeze(0))
    return mag[0].double().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="YAML (padrão: configs/unet.yaml)")
    parser.add_argument("--data", default="data/processed", help="saída do prepare_data.py")
    parser.add_argument("--out", default="checkpoints/nmf_dicts.npz")
    parser.add_argument("--history", default="results/nmf_history.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ncfg = cfg["nmf"]
    seed = cfg["train"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    tracks = load_split(args.data, "train")
    rng = np.random.default_rng(seed)
    n = min(ncfg["n_train_tracks"], len(tracks))
    chosen = sorted(rng.choice(len(tracks), size=n, replace=False))
    names = [tracks[i]["name"] for i in chosen]
    print(f"{n} músicas de treino para os dicionários (de {len(tracks)})")

    vocal_mags = [magnitude(tracks[i]["vocals"]) for i in chosen]
    accomp_mags = [magnitude(tracks[i]["accomp"]) for i in chosen]

    t0 = time.time()
    W_v, W_a, hist_v, hist_a = fit_dictionaries(
        vocal_mags, accomp_mags,
        k_vocals=ncfg["k_vocals"], k_accomp=ncfg["k_accomp"],
        iters=ncfg["iters_train"], frames_per_track=ncfg["frames_per_track"], seed=seed)
    print(f"NMF: {time.time() - t0:.1f} s | KL voz {hist_v[0]:.4g} -> {hist_v[-1]:.4g} | "
          f"KL acomp. {hist_a[0]:.4g} -> {hist_a[-1]:.4g}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, W_v=W_v.astype(np.float32), W_a=W_a.astype(np.float32),
             tracks=np.array(names), iters_test=ncfg["iters_test"])
    print(f"Dicionários salvos em {out}: W_v {W_v.shape}, W_a {W_a.shape}")

    hist_path = Path(args.history)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iter", "kl_vocals", "kl_accomp"])
        for i, (a, b) in enumerate(zip(hist_v, hist_a), start=1):
            w.writerow([i, a, b])


if __name__ == "__main__":
    main()
