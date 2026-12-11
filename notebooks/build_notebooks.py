"""Gera os notebooks do projeto a partir deste script (fonte única, fácil de revisar).

Uso (da raiz do repositório):
    python notebooks/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploracao.ipynb
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


# ------------------------------------------------------------------ 01: exploração
explor = nbf.v4.new_notebook()
explor.cells = [
    md("""
# 01 · Exploração: espectrogramas, máscaras e escuta

Um trecho de uma música de teste: espectrogramas da mixtura e das fontes, a máscara de razão
ideal (IRM), a máscara da NMF supervisionada e, se houver checkpoint, a da U-Net. No fim,
os áudios para escuta.

Usa `data/processed` (MUSDB18 completo) se existir; senão, os trechos de 7 s (`data/processed_7s`).
"""),
    code("""
import os, sys
from pathlib import Path
# Garante que o notebook rode a partir da raiz do repositório.
if Path.cwd().name == "notebooks":
    os.chdir("..")
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import torch
import matplotlib.pyplot as plt
from IPython.display import Audio, display

from src.config import SR, HOP, N_FFT, PATCH_FRAMES
from src.tf import stft, istft
from src.oracle import irm
from src.nmf import separate_nmf
from src.separate import load_nmf, load_unet, unet_mask

def first_existing(*paths):
    return next((Path(p) for p in paths if Path(p).exists()), None)

DATA = first_existing("data/processed", "data/processed_7s")
NMF = first_existing("checkpoints/nmf_dicts.npz", "checkpoints/smoke_7s/nmf_dicts.npz")
UNET = first_existing("checkpoints/unet_best.pt", "checkpoints/smoke_7s/unet_best.pt")
print("dados:", DATA, "| NMF:", NMF, "| U-Net:", UNET)
"""),
    code("""
# Escolhe uma música de teste (semente fixa) e um trecho de até 128 frames (~12 s).
rng = np.random.default_rng(42)
files = sorted((DATA / "test").glob("*.npz"))
f = files[rng.integers(len(files))]
d = np.load(f)
L = (PATCH_FRAMES - 1) * HOP
start = int(rng.integers(0, max(1, len(d["mix"]) - L)))
mix, voc, acc = (d[k][start:start + L] for k in ("mix", "vocals", "accomp"))
print(f"{f.stem}: trecho de {len(mix) / SR:.1f} s a partir de {start / SR:.1f} s")

to_t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
mag_x, phase_x = stft(to_t(mix))
mag_v, _ = stft(to_t(voc))
mag_a, _ = stft(to_t(acc))
print("formato da STFT:", tuple(mag_x.shape), "(batch, bins, frames)")
"""),
    md("## Espectrogramas (dB)"),
    code("""
db = lambda m: 20 * np.log10(m.squeeze().numpy() + 1e-8)
extent = [0, mag_x.shape[-1] * HOP / SR, 0, SR / 2]
vmax = db(mag_x).max()
fig, axes = plt.subplots(1, 3, figsize=(14, 3.5), sharey=True)
for ax, (t, m) in zip(axes, [("Mixtura", mag_x), ("Voz", mag_v), ("Acompanhamento", mag_a)]):
    im = ax.imshow(db(m), origin="lower", aspect="auto", extent=extent, cmap="magma", vmin=vmax - 80, vmax=vmax)
    ax.set_title(t); ax.set_xlabel("tempo (s)")
axes[0].set_ylabel("frequência (Hz)")
fig.colorbar(im, ax=axes, label="dB"); plt.show()
"""),
    md("""
## Máscaras da voz

- **IRM:** $M = |V| / (|V| + |A|)$, calculada com as fontes verdadeiras (oráculo).
- **NMF:** máscara de Wiener $M_v = W_v H_v / (W H)$ com os dicionários aprendidos.
- **U-Net:** saída da rede (se houver checkpoint).
"""),
    code("""
masks = {"IRM (oráculo)": irm(mag_v, mag_a)[0].numpy()}
if NMF is not None:
    W_v, W_a, iters = load_nmf(NMF)
    masks["NMF"] = separate_nmf(mag_x[0].double().numpy(), W_v, W_a, iters)
if UNET is not None:
    masks["U-Net"] = unet_mask(load_unet(UNET), mag_x[0]).numpy()

fig, axes = plt.subplots(1, len(masks), figsize=(4.7 * len(masks), 3.5), sharey=True)
axes = np.atleast_1d(axes)
for ax, (t, M) in zip(axes, masks.items()):
    im = ax.imshow(M, origin="lower", aspect="auto", extent=extent, cmap="viridis", vmin=0, vmax=1)
    ax.set_title(t); ax.set_xlabel("tempo (s)")
axes[0].set_ylabel("frequência (Hz)")
fig.colorbar(im, ax=axes, label="máscara"); plt.show()
"""),
    md("## Escuta (8192 Hz: a banda vai só até 4096 Hz)"),
    code("""
def rec(M):
    # Voz estimada: máscara x magnitude da mixtura, com a fase da mixtura.
    return istft(torch.from_numpy(np.asarray(M, dtype=np.float32))[None] * mag_x, phase_x, length=len(mix))[0].numpy()

print("Mixtura"); display(Audio(mix, rate=SR))
print("Voz real"); display(Audio(voc, rate=SR))
for t, M in masks.items():
    v = rec(M)
    print(f"Voz estimada: {t}"); display(Audio(v, rate=SR))
    print(f"Acompanhamento estimado: {t}"); display(Audio(mix - v, rate=SR))
"""),
]

# ------------------------------------------------------------------ 02: treino no Colab
colab = nbf.v4.new_notebook()
colab.metadata["accelerator"] = "GPU"
colab.cells = [
    md("""
# 02 · Treino no Google Colab (GPU T4)

Antes: em *Ambiente de execução → Alterar o tipo de ambiente*, escolha **GPU (T4)**.

O que este notebook espera no Google Drive (ajuste os caminhos na célula de configuração):
- `PROJ_ZIP`: um zip do repositório (sem `data/`, `.venv/` e `results/estimates/`), ou o
  repositório já descompactado em `PROJ_DIR`.
- `MUSDB_ZIP`: o `musdb18.zip` baixado do Zenodo.

Os checkpoints e os logs vão **direto para o Drive** a cada avaliação (se a sessão cair,
nada se perde; rode de novo com `--resume`).
"""),
    code("""
from google.colab import drive
drive.mount("/content/drive")
"""),
    code("""
# ---------- Configuração (ajuste) ----------
DRIVE = "/content/drive/MyDrive/cmc15"
PROJ_ZIP = f"{DRIVE}/cmc15-separacao.zip"      # ou deixe None se o projeto já estiver em PROJ_DIR
PROJ_DIR = "/content/cmc15-separacao"
MUSDB_ZIP = f"{DRIVE}/musdb18.zip"
CKPT_DIR = f"{DRIVE}/checkpoints"              # checkpoints salvos aqui, a cada avaliação
LOG_DIR = f"{DRIVE}/results"                   # train_log_*.csv
PROCESSED_NPZ_ON_DRIVE = f"{DRIVE}/processed"  # cache dos .npz (evita reprocessar em outra sessão)
"""),
    code("""
import os
if PROJ_ZIP and not os.path.exists(PROJ_DIR):
    !unzip -q "{PROJ_ZIP}" -d /content/
%cd {PROJ_DIR}
!pip install -q -r requirements.txt
!nvidia-smi -L
"""),
    code("""
# Dados: usa o cache de .npz do Drive se existir; senão, descompacta o MUSDB18 e processa (~15-30 min).
import os
if os.path.exists(f"{PROCESSED_NPZ_ON_DRIVE}/index.csv"):
    !cp -r "{PROCESSED_NPZ_ON_DRIVE}" data/processed
else:
    !mkdir -p /content/musdb18 && unzip -q "{MUSDB_ZIP}" -d /content/musdb18
    !python scripts/prepare_data.py --root /content/musdb18 --out data/processed
    !mkdir -p "{PROCESSED_NPZ_ON_DRIVE}" && cp -r data/processed/. "{PROCESSED_NPZ_ON_DRIVE}/"
!head -3 data/processed/index.csv && wc -l data/processed/index.csv
"""),
    code("""
# Teste de sanidade (~1 min): a perda deve se aproximar do piso impresso.
!python scripts/train_unet.py --data data/processed --overfit-one 300
"""),
    code("""
# Treino com skip connections (modelo principal). Rode de novo com --resume se a sessão cair.
!python scripts/train_unet.py --data data/processed --out "{CKPT_DIR}" --log-dir "{LOG_DIR}" --resume
"""),
    code("""
# Ablação: sem skip connections.
!python scripts/train_unet.py --data data/processed --no-skips --out "{CKPT_DIR}" --log-dir "{LOG_DIR}" --resume
"""),
    code("""
# Confere o que ficou no Drive (os *_best.pt são os que vão para o zip de entrega).
!ls -la "{CKPT_DIR}" "{LOG_DIR}"
"""),
]

for nb, name in [(explor, "01_exploracao.ipynb"), (colab, "02_treino_colab.ipynb")]:
    nb.metadata.setdefault("kernelspec", {"name": "python3", "display_name": "Python 3", "language": "python"})
    nbf.write(nb, HERE / name)
    print("gerado:", HERE / name)
