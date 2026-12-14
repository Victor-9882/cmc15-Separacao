"""Gera as figuras e a tabela-resumo do relatório (PDF vetorial, coluna IEEE).

Figuras em {results}/figures/:
    1. espectrogramas.pdf   mixtura, voz real, voz U-Net e voz NMF (dB), mesmo trecho
    2. mascaras.pdf         máscaras IRM, U-Net e NMF do mesmo trecho, mais a razão |V|/|X|
                            (máscara que recuperaria |V|; > 1 onde a IRM não alcança).
                            Grava em mascaras_info.txt o SDR da IRM no trecho com a fase
                            da mixtura e com a fase verdadeira da voz.
    3. boxplot_sdr_voz.pdf  SDR da voz por método (uma caixa por método)
    4. curvas_perda.pdf     perdas de treino e validação, com e sem skips
Tabela: {results}/summary_table.tex (mediana de SDR, SIR e SAR; requer \\usepackage{booktabs}).

Cada item é pulado (com aviso) se faltar o que ele precisa.

Uso:
    python scripts/make_figures.py
    python scripts/make_figures.py --results results/smoke_7s --data data/processed_7s \\
        --unet checkpoints/smoke_7s/unet_best.pt --nmf checkpoints/smoke_7s/nmf_dicts.npz --logs results/smoke_7s
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sem janela: só grava arquivos
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import HOP, N_FFT, PATCH_FRAMES, SR  # noqa: E402

# ---------- Estilo: coluna IEEE (3,5 pol.), fonte de 8 pt, tudo vetorial ----------
COL_W = 3.5
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,  # fontes embutidas (TrueType)
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9c9c9c", "axes.linewidth": 0.6, "grid.color": "#e5e5e5", "grid.linewidth": 0.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
TEXT = "#3b3b3b"
BLUE, ORANGE = "#257de0", "#f47230"  # cores categóricas 1 e 2 (validadas para daltonismo)
# Escala sequencial de um único matiz (branco -> azul escuro) para dB e máscaras.
SEQ = LinearSegmentedColormap.from_list(
    "azul", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

LABELS = {"irm": "IRM\n(oráculo)", "openunmix": "Open-\nUnmix", "unet": "U-Net",
          "unet_noskip": "U-Net\nsem skips", "nmf": "NMF"}
ORDER = ["irm", "openunmix", "unet", "unet_noskip", "nmf"]
LATEX_NAMES = {"irm": "IRM (oráculo)", "openunmix": "Open-Unmix (\\texttt{umxhq})", "unet": "U-Net",
               "unet_noskip": "U-Net sem skips", "nmf": "NMF supervisionada"}


def pick_segment(results: Path, data: Path, track: str, start_s: float):
    """Escolhe a música e o início do trecho das figuras 1 e 2.

    Padrão: o 1º exemplo de áudio do evaluate.py (results/audio_examples/exemplos.csv);
    sem ele, a 1ª música de teste a partir do início.
    """
    ex = results / "audio_examples" / "exemplos.csv"
    if track is None and ex.exists():
        with open(ex, encoding="utf-8") as f:
            first = next(csv.DictReader(f))
        track, start_s = first["track"], float(first["start_s"]) if start_s is None else start_s
    if track is None:
        track = sorted(Path(data, "test").glob("*.npz"))[0].stem
    return Path(data, "test", f"{track}.npz"), track, start_s or 0.0


def segment_masks(npz_path, start_s, unet_path, nmf_path):
    """Calcula magnitudes e máscaras de um trecho de 128 frames (~12 s).

    Saída:
        dict com mag_x, mag_v (512, T), phase_x, phase_v (512, T), as formas de onda
        do trecho (seg) e masks {'irm', 'unet', 'nmf'} (as que existirem).
    """
    from src.nmf import separate_nmf
    from src.oracle import irm
    from src.separate import load_nmf, load_unet, unet_mask
    from src.tf import stft

    with np.load(npz_path) as d:
        n0 = int(start_s * SR)
        L = (PATCH_FRAMES - 1) * HOP
        seg = {k: d[k][n0:n0 + L] for k in ("mix", "vocals", "accomp")}
    to_t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
    mag_x, phase_x = (a[0] for a in stft(to_t(seg["mix"])))
    mag_v, phase_v = (a[0] for a in stft(to_t(seg["vocals"])))
    mag_a = stft(to_t(seg["accomp"]))[0][0]
    masks = {"irm": irm(mag_v, mag_a).numpy()}
    if unet_path and Path(unet_path).exists():
        masks["unet"] = unet_mask(load_unet(unet_path), mag_x).numpy()
    else:
        print(f"[aviso] sem U-Net ({unet_path}): figuras 1-2 sem a U-Net")
    if nmf_path and Path(nmf_path).exists():
        W_v, W_a, iters = load_nmf(nmf_path)
        masks["nmf"] = separate_nmf(mag_x.double().numpy(), W_v, W_a, iters)
    else:
        print(f"[aviso] sem NMF ({nmf_path}): figuras 1-2 sem a NMF")
    return {"mag_x": mag_x.numpy(), "mag_v": mag_v.numpy(), "phase_x": phase_x.numpy(),
            "phase_v": phase_v.numpy(), "seg": seg, "masks": masks}


def _tf_axes(ax, T, show_x=True, show_y=True):
    """Imagem tempo-frequência com eixos em segundos e kHz."""
    ax.set_xlim(0, T * HOP / SR)
    ax.set_ylim(0, SR / 2 / 1000)
    # tick_params (e não set_xticklabels([])) para não apagar os rótulos de eixos compartilhados.
    if show_x:
        ax.set_xlabel("tempo (s)")
    else:
        ax.tick_params(labelbottom=False)
    if show_y:
        ax.set_ylabel("freq. (kHz)")
    else:
        ax.tick_params(labelleft=False)


def fig_spectrograms(seg, track, out):
    """Figura 1: espectrogramas em dB (mixtura, voz real, voz U-Net, voz NMF)."""
    mag_x, masks = seg["mag_x"], seg["masks"]
    panels = [("Mixtura", mag_x), ("Voz real", seg["mag_v"])]
    if "unet" in masks:
        panels.append(("Voz: U-Net", masks["unet"] * mag_x))
    if "nmf" in masks:
        panels.append(("Voz: NMF", masks["nmf"] * mag_x))
    db = lambda m: 20 * np.log10(m + 1e-8)
    vmax = db(mag_x).max()
    vmin = vmax - 80  # 80 dB de faixa dinâmica
    T = mag_x.shape[1]
    extent = [0, T * HOP / SR, 0, SR / 2 / 1000]
    rows = int(np.ceil(len(panels) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(COL_W, 1.45 * rows + 0.35), squeeze=False)
    for k, ax in enumerate(axes.flat):
        if k >= len(panels):
            ax.axis("off")
            continue
        title, m = panels[k]
        im = ax.imshow(db(m), origin="lower", aspect="auto", extent=extent, cmap=SEQ,
                       vmin=vmin, vmax=vmax, interpolation="nearest", rasterized=True)
        ax.set_title(title, color=TEXT)
        _tf_axes(ax, T, show_x=k >= len(panels) - 2, show_y=k % 2 == 0)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9, pad=0.02)
    cb.set_label("dB")
    cb.outline.set_visible(False)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"figura 1: {out} (trecho de '{track}')")


VOICE_FLOOR_DB = 40  # bins da voz a mais de 40 dB abaixo do pico do trecho = voz inativa


def fig_masks(seg, track, out):
    """Figura 2: máscaras da voz (IRM, U-Net, NMF) e a razão |V|/|X|, em grade 2x2.

    O 4º painel mostra |V|/|X|, a máscara que recuperaria exatamente |V|. Onde ela
    passa de 1 (voz e acompanhamento se cancelam em parte, |V| > |X|), nenhuma
    máscara em [0, 1] alcança |V|: esses bins saem em laranja (cor "acima da escala").
    Bins com a voz inativa (VOICE_FLOOR_DB abaixo do pico) ficam em cinza.
    """
    names = [("irm", "IRM (oráculo)"), ("unet", "U-Net"), ("nmf", "NMF")]
    panels = [(t, seg["masks"][k]) for k, t in names if k in seg["masks"]]
    mag_x, mag_v = seg["mag_x"], seg["mag_v"]
    ratio = mag_v / (mag_x + 1e-8)
    active = 20 * np.log10(mag_v + 1e-8) > 20 * np.log10(mag_v.max()) - VOICE_FLOOR_DB
    panels.append((r"$|V|/|X|$ (laranja: $>1$)", np.where(active, ratio, np.nan)))
    cmap = SEQ.with_extremes(over=ORANGE, bad="#ececec")
    T = mag_x.shape[1]
    extent = [0, T * HOP / SR, 0, SR / 2 / 1000]
    rows = int(np.ceil(len(panels) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(COL_W, 1.45 * rows + 0.35), squeeze=False)
    for k, ax in enumerate(axes.flat):
        if k >= len(panels):
            ax.axis("off")
            continue
        title, m = panels[k]
        im = ax.imshow(m, origin="lower", aspect="auto", extent=extent, cmap=cmap,
                       vmin=0, vmax=1, interpolation="nearest", rasterized=True)
        ax.set_title(title, color=TEXT)
        _tf_axes(ax, T, show_x=k >= len(panels) - 2, show_y=k % 2 == 0)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9, pad=0.02, extend="max")
    cb.set_label("máscara da voz")
    cb.outline.set_visible(False)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    over = (ratio > 1) & active
    frac = over.sum() / active.sum()
    energy = (mag_v[over] ** 2).sum() / (mag_v[active] ** 2).sum()
    print(f"figura 2: {out} (|V| > |X| em {100 * frac:.1f}% dos bins com voz ativa, "
          f"{100 * energy:.1f}% da energia da voz)")
    return frac, energy


def irm_phase_sdr(seg):
    """SDR (BSS Eval v4, como no evaluate.py) da voz da IRM no trecho das figuras,
    reconstruída com a fase da mixtura (o método real) e com a fase verdadeira da voz.

    Saída:
        (sdr_fase_mixtura, sdr_fase_voz) em dB.
    """
    from src.metrics import evaluate_track
    from src.tf import istft

    w = seg["seg"]
    n = len(w["mix"])
    est_mag = torch.from_numpy(seg["masks"]["irm"] * seg["mag_x"]).unsqueeze(0)
    out = []
    for ph in (seg["phase_x"], seg["phase_v"]):
        v_hat = istft(est_mag, torch.from_numpy(ph).unsqueeze(0), length=n)[0].numpy()
        refs = np.stack([w["vocals"], w["accomp"]])
        ests = np.stack([v_hat, w["mix"] - v_hat])
        out.append(evaluate_track(refs, ests, SR)["vocals"]["SDR"])
    return tuple(out)


def read_metrics(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("SDR", "SIR", "SAR"):
            r[k] = float(r[k])
    return rows


def fig_boxplot(rows, out):
    """Figura 3: boxplot do SDR da voz, uma caixa por método (uma música = um ponto)."""
    methods = [m for m in ORDER if any(r["method"] == m for r in rows)]
    data = []
    for m in methods:
        v = np.array([r["SDR"] for r in rows if r["method"] == m and r["source"] == "vocals"])
        data.append(v[~np.isnan(v)])
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    ax.boxplot(data, widths=0.5, showfliers=False, medianprops={"color": BLUE, "linewidth": 2},
               boxprops={"color": TEXT, "linewidth": 0.8}, whiskerprops={"color": TEXT, "linewidth": 0.8},
               capprops={"color": TEXT, "linewidth": 0.8})
    rng = np.random.default_rng(0)  # deslocamento horizontal dos pontos, fixo
    for i, v in enumerate(data, start=1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=6, color=BLUE, alpha=0.45,
                   linewidths=0, zorder=3)
    ax.set_xticks(range(1, len(methods) + 1), [LABELS[m] for m in methods])
    ax.set_ylabel("SDR da voz (dB)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    n = len(data[0]) if data else 0
    ax.set_title(f"Cada ponto: uma música ({n} no total), mediana das janelas de 1 s",
                 color=TEXT, loc="left")
    fig.savefig(out)
    plt.close(fig)
    print(f"figura 3: {out}")


def fig_losses(logs: Path, out):
    """Figura 4: perdas de treino (tracejada) e validação (contínua), com e sem skips."""
    variants = [("unet", "com skips", BLUE), ("unet_noskip", "sem skips", ORANGE)]
    found = [(v, lab, c) for v, lab, c in variants if (logs / f"train_log_{v}.csv").exists()]
    if not found:
        print(f"[aviso] figura 4: sem train_log_*.csv em {logs}")
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    for v, lab, c in found:
        with open(logs / f"train_log_{v}.csv") as f:
            rows = list(csv.DictReader(f))
        step = np.array([int(r["step"]) for r in rows])
        tr = np.array([float(r["train_loss"]) for r in rows])
        va = np.array([float(r["val_loss"]) for r in rows])
        ax.plot(step, tr, color=c, linewidth=1.2, linestyle="--", label=f"treino ({lab})")
        ax.plot(step, va, color=c, linewidth=2, label=f"validação ({lab})")
        best = int(np.argmin(va))
        ax.plot(step[best], va[best], "o", color=c, markersize=5, markeredgecolor="white", zorder=4)
        # Rótulo direto no fim da curva de validação (a cor laranja tem pouco contraste sozinha).
        ax.annotate(lab, (step[-1], va[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=7)
    ax.set_xlabel("passo de treino")
    ax.set_ylabel("perda L1")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    # Legenda abaixo do gráfico, para não cobrir as curvas.
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.margins(x=0.12)
    fig.savefig(out)
    plt.close(fig)
    print(f"figura 4: {out} (círculo = melhor validação)")


def summary_table(rows, out):
    """Tabela LaTeX: mediana sobre as músicas de SDR, SIR e SAR, para voz e acompanhamento."""
    methods = [m for m in ORDER if any(r["method"] == m for r in rows)]
    med = {}
    for m in methods:
        for s in ("vocals", "accomp"):
            for k in ("SDR", "SIR", "SAR"):
                v = np.array([r[k] for r in rows if r["method"] == m and r["source"] == s])
                med[m, s, k] = np.nanmedian(v) if np.any(~np.isnan(v)) else np.nan
    lines = [
        "% Gerado por scripts/make_figures.py. Requer \\usepackage{booktabs}.",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Mediana sobre as músicas de teste das métricas BSS Eval v4 (dB).}",
        "\\label{tab:resumo}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Voz} & \\multicolumn{3}{c}{Acompanhamento} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
        "Método & SDR & SIR & SAR & SDR & SIR & SAR \\\\",
        "\\midrule",
    ]
    for m in methods:
        vals = [med[m, s, k] for s in ("vocals", "accomp") for k in ("SDR", "SIR", "SAR")]
        lines.append(LATEX_NAMES[m] + " & " + " & ".join(f"{v:.2f}" for v in vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"tabela: {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--unet", default="checkpoints/unet_best.pt")
    p.add_argument("--nmf", default="checkpoints/nmf_dicts.npz")
    p.add_argument("--logs", default=None, help="pasta dos train_log_*.csv (padrão: --results)")
    p.add_argument("--track", default=None, help="música das figuras 1-2 (padrão: exemplo 1)")
    p.add_argument("--start-s", type=float, default=None, help="início do trecho (s)")
    p.add_argument("--only", nargs="+", default=None,
                   choices=["espectrogramas", "mascaras", "boxplot", "tabela", "perdas"],
                   help="gera só estes itens (padrão: todos)")
    args = p.parse_args()

    torch.manual_seed(0)
    results = Path(args.results)
    figs = results / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    want = lambda item: args.only is None or item in args.only

    npz, track, start_s = pick_segment(results, Path(args.data), args.track, args.start_s)
    if want("espectrogramas") or want("mascaras"):
        if npz.exists():
            seg = segment_masks(npz, start_s, args.unet, args.nmf)
            if want("espectrogramas"):
                fig_spectrograms(seg, track, figs / "espectrogramas.pdf")
            if want("mascaras"):
                frac, energy = fig_masks(seg, track, figs / "mascaras.pdf")
                sdr_x, sdr_v = irm_phase_sdr(seg)
                info = (f"Trecho: '{track}', início {start_s:.2f} s, {PATCH_FRAMES} quadros.\n"
                        f"Voz ativa: bins até {VOICE_FLOOR_DB} dB abaixo do pico de |V| no trecho.\n"
                        f"|V| > |X| em {100 * frac:.1f}% dos bins com voz ativa "
                        f"({100 * energy:.1f}% da energia da voz nesses bins).\n"
                        f"SDR da voz da IRM no trecho (BSS Eval v4): fase da mixtura {sdr_x:.2f} dB; "
                        f"fase verdadeira da voz {sdr_v:.2f} dB.\n")
                (figs / "mascaras_info.txt").write_text(info, encoding="utf-8")
                print(info, end="")
        else:
            print(f"[aviso] figuras 1-2: {npz} não existe")

    metrics = results / "metrics_per_track.csv"
    if want("boxplot") or want("tabela"):
        if metrics.exists():
            rows = read_metrics(metrics)
            if want("boxplot"):
                fig_boxplot(rows, figs / "boxplot_sdr_voz.pdf")
            if want("tabela"):
                summary_table(rows, results / "summary_table.tex")
        else:
            print(f"[aviso] figura 3 e tabela: {metrics} não existe (rode scripts/evaluate.py)")

    if want("perdas"):
        fig_losses(Path(args.logs) if args.logs else results, figs / "curvas_perda.pdf")


if __name__ == "__main__":
    main()
