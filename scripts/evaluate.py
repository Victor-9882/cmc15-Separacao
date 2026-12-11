"""Avalia todos os métodos no conjunto de teste.

Métodos: irm (oráculo), nmf, unet, unet_noskip, openunmix. Um método cujo
arquivo necessário não existe (checkpoint, dicionários ou estimativas do
Open-Unmix) é pulado com um aviso.

Cache (para rodar de novo sem recomputar):
    {results}/estimates/{método}/{música}.npz      estimativas (vocals, accomp)
    {results}/metrics_cache/{método}/{música}.json métricas da música
Cada estimativa guarda a "origem" (arquivo do modelo + data de modificação);
se o checkpoint mudar, a estimativa e as métricas são recalculadas.

Saída:
    {results}/metrics_per_track.csv   método, música, fonte, SDR, SIR, SAR, n_janelas
    {results}/metrics_summary.csv     mediana sobre as músicas, por método e fonte
    {results}/audio_examples/         3 trechos de ~15 s de todos os métodos
    {results}/sanity_checks.txt       verificações de sanidade (fatos, sem interpretação)

Uso:
    python scripts/evaluate.py --data data/processed
    python scripts/evaluate.py --data data/processed_7s --results results/smoke_7s \\
        --unet checkpoints/smoke_7s/unet_best.pt --nmf checkpoints/smoke_7s/nmf_dicts.npz
"""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio_io import save_wav  # noqa: E402
from src.config import SR, load_config  # noqa: E402

METHODS = ["irm", "nmf", "unet", "unet_noskip", "openunmix"]
METRICS = ["SDR", "SIR", "SAR"]
EXAMPLE_SECONDS = 15


def origin_of(path) -> str:
    """Identifica a versão de um arquivo de modelo (caminho + data de modificação)."""
    p = Path(path)
    return f"{p.resolve()}@{int(p.stat().st_mtime)}"


def compute_metrics_job(job):
    """Calcula as métricas de uma (método, música). Roda num processo separado."""
    from src.metrics import evaluate_track

    track_path, est_path, metrics_path, origin = job
    with np.load(track_path) as d:
        refs = np.stack([d["vocals"], d["accomp"]])
    with np.load(est_path) as e:
        ests = np.stack([e["vocals"], e["accomp"]])
    res = evaluate_track(refs, ests, SR)
    res["origin"] = origin
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(res, f)
    return metrics_path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--data", default="data/processed")
    p.add_argument("--split", default="test")
    p.add_argument("--results", default="results")
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--unet", default="checkpoints/unet_best.pt")
    p.add_argument("--unet-noskip", default="checkpoints/unet_noskip_best.pt")
    p.add_argument("--nmf", default="checkpoints/nmf_dicts.npz")
    p.add_argument("--openunmix-dir", default=None,
                   help="estimativas do run_openunmix.py (padrão: {results}/estimates/openunmix)")
    p.add_argument("--overlap", action="store_true", help="U-Net com blocos sobrepostos")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="processos para o museval")
    args = p.parse_args()

    cfg = load_config(args.config)
    seed = cfg["train"]["seed"]
    results = Path(args.results)
    track_files = sorted(Path(args.data, args.split).glob("*.npz"))
    if not track_files:
        sys.exit(f"nenhuma música em {Path(args.data, args.split)}")
    print(f"{len(track_files)} músicas em {Path(args.data, args.split)}")

    # ---------- 1. Estimativas (com cache) ----------
    import torch

    from src.separate import load_nmf, load_unet, separate_track

    torch.manual_seed(seed)
    ou_dir = Path(args.openunmix_dir) if args.openunmix_dir else results / "estimates" / "openunmix"
    methods = []
    for m in args.methods:
        need = {"nmf": args.nmf, "unet": args.unet, "unet_noskip": args.unet_noskip}.get(m)
        if need is not None and not Path(need).exists():
            print(f"[aviso] {m}: {need} não existe; método pulado")
            continue
        if m == "openunmix" and not any(ou_dir.glob("*.npz")):
            print(f"[aviso] openunmix: sem estimativas em {ou_dir}; rode scripts/run_openunmix.py")
            continue
        methods.append(m)

    models = {}
    for m in methods:
        if m in ("unet", "unet_noskip"):
            path = args.unet if m == "unet" else args.unet_noskip
            models[m] = (load_unet(path, "cpu"), origin_of(path))
        elif m == "nmf":
            W_v, W_a, iters = load_nmf(args.nmf)
            models[m] = ((W_v, W_a, iters), origin_of(args.nmf))
        elif m == "irm":
            models[m] = (None, "irm")

    jobs = []
    t0 = time.time()
    for m in methods:
        est_dir = ou_dir if m == "openunmix" else results / "estimates" / m
        est_dir.mkdir(parents=True, exist_ok=True)
        n_new = 0
        for tf in track_files:
            est_path = est_dir / tf.name
            if m == "openunmix":
                if not est_path.exists():
                    print(f"[aviso] openunmix: falta {est_path.name}; música pulada")
                    continue
                origin = origin_of(est_path)
            else:
                model, origin = models[m]
                cached = False
                if est_path.exists():
                    with np.load(est_path) as e:
                        cached = "origin" in e and str(e["origin"]) == origin
                if not cached:
                    with np.load(tf) as d:
                        mix, voc, acc = d["mix"], d["vocals"], d["accomp"]
                    if m == "irm":
                        ve, ae = separate_track(mix, "irm", vocals=voc, accomp=acc)
                    elif m == "nmf":
                        W_v, W_a, iters = model
                        ve, ae = separate_track(mix, "nmf", W_v=W_v, W_a=W_a, iters=iters)
                    else:
                        ve, ae = separate_track(mix, "unet", model=model, overlap=args.overlap)
                    np.savez(est_path, vocals=ve, accomp=ae, origin=origin)
                    n_new += 1
            # Métricas: recalcula se não houver cache ou se a estimativa mudou.
            mpath = results / "metrics_cache" / m / f"{tf.stem}.json"
            ok = False
            if mpath.exists():
                with open(mpath) as f:
                    ok = json.load(f).get("origin") == origin
            if not ok:
                jobs.append((str(tf), str(est_path), str(mpath), origin))
        print(f"{m}: {n_new} estimativas novas ({time.time() - t0:.0f} s)")

    # ---------- 2. Métricas (museval, em paralelo) ----------
    if jobs:
        print(f"museval: {len(jobs)} avaliações com {args.workers} processos...")
        t1 = time.time()
        # Um thread de BLAS por processo, para não disputar núcleos.
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            for k, _ in enumerate(ex.map(compute_metrics_job, jobs), start=1):
                if k % 25 == 0 or k == len(jobs):
                    print(f"  {k}/{len(jobs)} ({time.time() - t1:.0f} s)")

    # ---------- 3. CSVs ----------
    rows = []
    for m in methods:
        for tf in track_files:
            mpath = results / "metrics_cache" / m / f"{tf.stem}.json"
            if not mpath.exists():
                continue
            with open(mpath) as f:
                res = json.load(f)
            for src in ("vocals", "accomp"):
                r = res[src]
                rows.append({"method": m, "track": tf.stem, "source": src,
                             **{k: r[k] for k in METRICS}, "n_windows": r["n_windows"]})
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "metrics_per_track.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "track", "source", *METRICS, "n_windows"])
        w.writeheader()
        w.writerows(rows)

    summary = []
    for m in methods:
        for src in ("vocals", "accomp"):
            sel = [r for r in rows if r["method"] == m and r["source"] == src]
            entry = {"method": m, "source": src,
                     "n_tracks": sum(not np.isnan(r["SDR"]) for r in sel)}
            for k in METRICS:
                vals = np.array([r[k] for r in sel], dtype=float)
                entry[k] = float(np.nanmedian(vals)) if np.any(~np.isnan(vals)) else float("nan")
            summary.append(entry)
    with open(results / "metrics_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "source", *METRICS, "n_tracks"])
        w.writeheader()
        for e in summary:
            w.writerow({**e, **{k: f"{e[k]:.3f}" for k in METRICS}})
    print("\nMediana sobre as músicas:")
    print(f"{'método':<12} {'fonte':<7} " + " ".join(f"{k:>7}" for k in METRICS) + "  n")
    for e in summary:
        print(f"{e['method']:<12} {e['source']:<7} " + " ".join(f"{e[k]:7.2f}" for k in METRICS)
              + f"  {e['n_tracks']}")

    # ---------- 4. Exemplos de áudio (trechos fixos por semente) ----------
    rng = np.random.default_rng(seed)
    n_ex = min(3, len(track_files))
    chosen = sorted(rng.choice(len(track_files), size=n_ex, replace=False))
    ex_dir = results / "audio_examples"
    ex_rows = []
    L = EXAMPLE_SECONDS * SR
    for k, idx in enumerate(chosen, start=1):
        tf = track_files[idx]
        with np.load(tf) as d:
            mix, voc, acc = d["mix"], d["vocals"], d["accomp"]
        start = int(rng.integers(0, max(1, len(mix) - L + 1)))
        sl = slice(start, start + L)
        folder = ex_dir / f"{k}_{tf.stem}"
        save_wav(folder / "mixtura.wav", mix[sl], SR)
        save_wav(folder / "referencia_voz.wav", voc[sl], SR)
        save_wav(folder / "referencia_acompanhamento.wav", acc[sl], SR)
        for m in methods:
            est_path = (ou_dir if m == "openunmix" else results / "estimates" / m) / tf.name
            if est_path.exists():
                with np.load(est_path) as e:
                    save_wav(folder / f"{m}_voz.wav", e["vocals"][sl], SR)
                    save_wav(folder / f"{m}_acompanhamento.wav", e["accomp"][sl], SR)
        ex_rows.append({"exemplo": k, "track": tf.stem, "start_s": round(start / SR, 2),
                        "dur_s": round(min(L, len(mix) - start) / SR, 2)})
    with open(ex_dir / "exemplos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["exemplo", "track", "start_s", "dur_s"])
        w.writeheader()
        w.writerows(ex_rows)

    # ---------- 5. Verificações de sanidade (fatos, sem interpretação) ----------
    med = {(e["method"], e["source"]): e["SDR"] for e in summary}
    lines = ["Verificações de sanidade (mediana do SDR sobre as músicas). Só fatos; interpretar é do grupo.", ""]
    phase_reusing = [m for m in ("nmf", "unet", "unet_noskip") if (m, "vocals") in med]
    if ("irm", "vocals") in med and phase_reusing:
        for src in ("vocals", "accomp"):
            best = max(phase_reusing, key=lambda m: med[(m, src)])
            lines.append(f"[{src}] IRM ({med[('irm', src)]:.2f} dB) > melhor método que reaproveita a fase "
                         f"({best}, {med[(best, src)]:.2f} dB)? {med[('irm', src)] > med[(best, src)]}")
    if ("unet", "vocals") in med and ("nmf", "vocals") in med:
        for src in ("vocals", "accomp"):
            lines.append(f"[{src}] U-Net ({med[('unet', src)]:.2f}) > NMF ({med[('nmf', src)]:.2f})? "
                         f"{med[('unet', src)] > med[('nmf', src)]}")
    for m in methods:
        if (m, "vocals") in med:
            lines.append(f"[{m}] SDR acompanhamento ({med[(m, 'accomp')]:.2f}) > SDR voz "
                         f"({med[(m, 'vocals')]:.2f})? {med[(m, 'accomp')] > med[(m, 'vocals')]}")
    (results / "sanity_checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nCSVs em {results}/ | exemplos em {ex_dir}/ | total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
