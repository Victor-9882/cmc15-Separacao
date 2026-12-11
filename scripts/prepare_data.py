"""Converte o MUSDB18 em arquivos .npz mono a 8192 Hz.

Para cada música dos subconjuntos train (splits 'train' e 'valid') e test:
pega as fontes `vocals` e `accompaniment`, converte para mono, reamostra para
8192 Hz e monta a mixtura linear `mix = vocals + accomp`. (A mixtura "master"
do MUSDB não é exatamente a soma das fontes, por causa da compressão AAC; a
soma linear garante que mix, vocals e accomp sejam coerentes entre si.)

Saída:
    {out}/{split}/{nome}.npz   com chaves mix, vocals, accomp (float32, (amostras,))
    {out}/index.csv            com colunas name, split, duration_s

Uso:
    python scripts/prepare_data.py --root /caminho/musdb18 --out data/processed
    python scripts/prepare_data.py --out data/processed_7s     # baixa os trechos de 7 s
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # permite `import src`

from src.audio_io import resample, to_mono  # noqa: E402
from src.config import ROOT, SR  # noqa: E402

# Pasta onde os trechos de 7 s são baixados quando --root não é dado.
SAMPLE_ROOT = ROOT / "data" / "musdb18-7"


def open_db(root, subset: str, split, is_wav: bool):
    """Abre um subconjunto do MUSDB18 com o pacote `musdb`.

    Entrada:
        root: pasta do MUSDB18 completo, ou None para baixar os trechos de 7 s.
        subset: 'train' ou 'test'.
        split: 'train', 'valid' ou None (o subconjunto test não tem split).
        is_wav: True se o dataset foi convertido para WAV com `musdbconvert`.
    Saída:
        objeto musdb.DB.
    """
    import musdb

    if root is None:
        return musdb.DB(root=str(SAMPLE_ROOT), download=True, subsets=subset, split=split)
    return musdb.DB(root=str(root), subsets=subset, split=split, is_wav=is_wav)


def process_track(track) -> dict:
    """Extrai voz e acompanhamento de uma música, em mono a SR Hz.

    Entrada:
        track: objeto musdb.MultiTrack (áudio estéreo a 44,1 kHz).
    Saída:
        dict com mix, vocals, accomp: arrays float32 (amostras,), mix = vocals + accomp.
    """
    vocals = to_mono(track.targets["vocals"].audio)          # (amostras_44k,)
    accomp = to_mono(track.targets["accompaniment"].audio)   # soma de drums+bass+other
    vocals = resample(vocals, track.rate, SR)
    accomp = resample(accomp, track.rate, SR)
    n = min(len(vocals), len(accomp))  # por segurança: mesmo comprimento
    vocals, accomp = vocals[:n], accomp[:n]
    return {"mix": vocals + accomp, "vocals": vocals, "accomp": accomp}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=None, help="pasta do MUSDB18 completo (sem ela: trechos de 7 s)")
    parser.add_argument("--out", default="data/processed", help="pasta de saída")
    parser.add_argument("--is-wav", action="store_true", help="dataset em WAV (musdbconvert)")
    parser.add_argument("--overwrite", action="store_true", help="refaz arquivos já existentes")
    args = parser.parse_args()

    out = Path(args.out)
    # (subconjunto do musdb, split do musdb, nome da pasta de saída)
    parts = [("train", "train", "train"), ("train", "valid", "valid"), ("test", None, "test")]

    rows = []
    t0 = time.time()
    for subset, split, folder in parts:
        db = open_db(args.root, subset, split, args.is_wav)
        (out / folder).mkdir(parents=True, exist_ok=True)
        print(f"[{folder}] {len(db.tracks)} músicas")
        for i, track in enumerate(db.tracks):
            path = out / folder / f"{track.name}.npz"
            if path.exists() and not args.overwrite:
                # Já processada: lê só o comprimento para o índice.
                with np.load(path) as d:
                    n = len(d["mix"])
            else:
                data = process_track(track)
                np.savez(path, **data)
                n = len(data["mix"])
            rows.append({"name": track.name, "split": folder, "duration_s": round(n / SR, 3)})
            print(f"  {i + 1:3d}/{len(db.tracks)} {track.name} ({n / SR:.1f} s)")

    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "split", "duration_s"])
        writer.writeheader()
        writer.writerows(rows)

    total_h = sum(r["duration_s"] for r in rows) / 3600
    print(f"Pronto: {len(rows)} músicas, {total_h:.2f} h de áudio, {time.time() - t0:.0f} s. Índice em {out / 'index.csv'}")


if __name__ == "__main__":
    main()
