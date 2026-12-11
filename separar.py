"""Separa uma música em voz e acompanhamento.

Uso:
    python separar.py musica.wav
    python separar.py musica.mp3 --metodo nmf --saida resultado/
    python separar.py musica.wav --checkpoint checkpoints/unet_best.pt

Aceita wav, flac, mp3 (e outros formatos que o ffmpeg leia) com qualquer taxa
de amostragem e número de canais: o áudio é convertido para mono e reamostrado
para 8192 Hz. Grava {saida}/voz.wav e {saida}/acompanhamento.wav a 8192 Hz.
Roda em CPU; não precisa do dataset, só do checkpoint.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.audio_io import load_audio, save_wav  # noqa: E402
from src.config import SR  # noqa: E402
from src.separate import default_checkpoint, load_nmf, load_unet, separate_track  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arquivo", help="música de entrada (wav, mp3, ...)")
    p.add_argument("--metodo", choices=["unet", "nmf"], default="unet")
    p.add_argument("--saida", default="saida_separacao", help="pasta de saída")
    p.add_argument("--checkpoint", default=None,
                   help="U-Net: checkpoints/unet_best.pt; NMF: checkpoints/nmf_dicts.npz")
    p.add_argument("--sobreposicao", action="store_true",
                   help="U-Net: blocos com 50%% de sobreposição (suaviza costuras, ~2x mais lento)")
    args = p.parse_args()

    t0 = time.time()
    mix = load_audio(args.arquivo, SR)  # soundfile (wav/flac/mp3) ou ffmpeg (m4a, ...)
    print(f"Entrada: {args.arquivo} ({len(mix) / SR:.1f} s, convertida para mono a {SR} Hz)")

    if args.metodo == "unet":
        ckpt = args.checkpoint or default_checkpoint("unet_best.pt")
        model = load_unet(ckpt, device="cpu")
        vocals, accomp = separate_track(mix, "unet", model=model, overlap=args.sobreposicao)
    else:
        ckpt = args.checkpoint or default_checkpoint("nmf_dicts.npz")
        W_v, W_a, iters = load_nmf(ckpt)
        vocals, accomp = separate_track(mix, "nmf", W_v=W_v, W_a=W_a, iters=iters)

    out = Path(args.saida)
    save_wav(out / "voz.wav", vocals, SR)
    save_wav(out / "acompanhamento.wav", accomp, SR)
    print(f"Método: {args.metodo} ({ckpt})")
    print(f"Gravado: {out / 'voz.wav'} e {out / 'acompanhamento.wav'}")
    print(f"Tempo total: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
