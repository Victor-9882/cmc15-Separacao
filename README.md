# Separação de voz × acompanhamento com U-Net (CMC-15, ITA 2026)

Projeto do Exame de CMC-15 (Inteligência Artificial). Dada a mixtura de uma música (mono),
o sistema estima duas fontes: **voz** e **acompanhamento** (todo o resto).

| # | Método | Papel |
|---|---|---|
| 1 | NMF supervisionada (divergência KL, regras multiplicativas) | baseline clássico |
| 2 | U-Net sobre o espectrograma de magnitude (Jansson et al., 2017) | **modelo principal** |
| 3 | U-Net sem skip connections | ablação |
| 4 | Máscara de razão ideal (IRM) | oráculo: teto dos métodos que reaproveitam a fase da mixtura |
| 5 | Open-Unmix pré-treinado (`umxhq`) | referência do estado da arte (só inferência) |

---

## 1. Instalação

Requisitos: Python ≥ 3.10 e `ffmpeg` no sistema.

```bash
sudo apt-get install ffmpeg          # Ubuntu (no Colab já vem instalado)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Máquina sem GPU (recomendado para só separar músicas):** instale antes a versão CPU do
PyTorch, que é bem menor. O `torchaudio` (dependência do Open-Unmix) precisa ter a mesma
versão do `torch`:

```bash
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Testes (a partir da raiz): `pytest` (42 testes, ~2 s).

---

## 2. Separar uma música (caminho principal)

```bash
python separar.py musica.wav
python separar.py musica.mp3 --saida resultado/
python separar.py musica.wav --metodo nmf
```

- Aceita wav, flac, mp3, m4a etc., com qualquer taxa de amostragem e número de canais. O áudio
  é convertido para mono e reamostrado para 8192 Hz.
- Grava `voz.wav` e `acompanhamento.wav` (8192 Hz, mono) na pasta de saída (padrão: `saida_separacao/`).
- Usa só o checkpoint (`checkpoints/unet_best.pt` ou `checkpoints/nmf_dicts.npz`), sem o dataset.
- Roda em CPU: uma música de 3 min leva cerca de 1 s com a U-Net e 5 s com a NMF.
- `--sobreposicao`: blocos da U-Net com 50% de sobreposição (suaviza costuras; ~2× mais lento).
- O resultado soa abafado: a 8192 Hz a banda vai só até 4096 Hz. É uma limitação da escolha
  de taxa (a mesma do artigo), não um defeito.

---

## 3. Reproduzir o treino e a avaliação

### 3.1 Dados (MUSDB18)

Peça acesso ao MUSDB18 no Zenodo (https://zenodo.org/records/1117372), baixe `musdb18.zip`
(≈4,4 GB) e descompacte, por exemplo, em `data/musdb18/` (com as pastas `train/` e `test/`).

```bash
python scripts/prepare_data.py --root data/musdb18 --out data/processed
```

Gera `data/processed/{train,valid,test}/*.npz` (voz, acompanhamento e a mixtura linear
`voz + acompanhamento`, mono a 8192 Hz) e `data/processed/index.csv`. Sem `--root`, o script
baixa os **trechos de 7 s** do MUSDB18 (≈150 MB), úteis para testar o pipeline:
`python scripts/prepare_data.py --out data/processed_7s`.

Observação: os trechos de 7 s são mais curtos que o recorte de treino (128 frames ≈ 11,9 s);
o dataset completa com zeros as músicas mais curtas que o recorte.

### 3.2 Baseline NMF

```bash
python scripts/fit_nmf.py --data data/processed     # -> checkpoints/nmf_dicts.npz
```

### 3.3 U-Net

```bash
python scripts/train_unet.py --data data/processed --overfit-one 300   # teste de sanidade
python scripts/train_unet.py --data data/processed                     # com skips
python scripts/train_unet.py --data data/processed --no-skips          # ablação
```

- Salva `checkpoints/{unet,unet_noskip}_best.pt` (melhor validação) e `*_last.pt` (para `--resume`).
- Registra as perdas em `results/train_log_{unet,unet_noskip}.csv`.
- No Google Colab: `notebooks/02_treino_colab.ipynb` (salva os checkpoints no Drive a cada avaliação).
- **Teste de sanidade:** a perda não vai a zero mesmo num único recorte, porque a máscara fica
  em [0, 1] e, nos bins em que voz e acompanhamento se cancelam, |V| > |X|. O script imprime esse
  piso; a perda deve se aproximar dele.

### 3.4 Open-Unmix e avaliação

```bash
python scripts/run_openunmix.py --root data/musdb18   # -> results/estimates/openunmix/
python scripts/evaluate.py --data data/processed      # -> results/metrics_*.csv
python scripts/make_figures.py                        # -> results/figures/*.pdf, results/summary_table.tex
```

- `evaluate.py` avalia os 5 métodos nas 50 músicas de teste com BSS Eval v4 (`museval`, janelas
  de 1 s, mediana sobre as janelas e depois sobre as músicas). Cacheia estimativas e métricas
  em `results/estimates/` e `results/metrics_cache/`; rodar de novo só recalcula o que mudou.
  Também salva 3 trechos de 15 s de todos os métodos em `results/audio_examples/` e as
  verificações de sanidade em `results/sanity_checks.txt`.
- **Sobre o Open-Unmix:** ele processa o áudio em resolução cheia (44,1 kHz, estéreo) e só
  depois a saída é reduzida para 8192 Hz mono para a avaliação. Os nossos métodos veem só o
  áudio reduzido. A comparação é uma referência, **não** uma disputa justa. A entrada dele é a
  soma linear das fontes a 44,1 kHz (a mesma mixtura dos outros métodos, antes da redução).
  Para caber na memória (6 GB de GPU), cada música é separada em trechos de 30 s com 2 s de
  sobreposição e transição linear (`--chunk-seconds 0` usa a música inteira). Nas 14 músicas
  testadas das duas formas, a diferença ficou 20–29 dB abaixo do sinal.
- **Filtro do BSS Eval:** o museval usa um filtro de distorção de 512 amostras, pensado para
  44,1 kHz. A 8192 Hz isso deixava SIR e SAR incoerentes (SDR > SIR), então `src/metrics.py`
  usa 95 amostras (a mesma duração, 11,6 ms). O SDR não depende dessa escolha.

### 3.5 Tempos aproximados

Medidos numa CPU de 16 núcleos sem GPU.

| Etapa | CPU (16 núcleos) | GPU (Colab T4) |
|---|---|---|
| `prepare_data.py` (MUSDB18 completo) | PREENCHER | similar (limitado pelo ffmpeg) |
| `fit_nmf.py` | PREENCHER | — (NumPy, CPU) |
| `train_unet.py`, por passo (lote 16) | 0,36 s (0,52 s com dois treinos em paralelo) | não medido |
| `train_unet.py`, treino completo | PREENCHER | não medido |
| `run_openunmix.py` (50 músicas) | PREENCHER | mais rápido |
| `evaluate.py` (5 métodos × 50 músicas) | PREENCHER | — |
| `separar.py`, música de 3 min | ~1 s (U-Net), ~5 s (NMF) | — |

---

## 4. Parâmetros

Todos os hiperparâmetros ficam em `configs/unet.yaml` (conferidos com Jansson et al., 2017, seção 3.1.2).

| Constante | Valor | Significado |
|---|---|---|
| `SR` | 8192 Hz | taxa de amostragem de trabalho (Nyquist = 4096 Hz) |
| `N_FFT` | 1024 | janela de Hann de 125 ms → 8 Hz por bin |
| `HOP` | 768 | salto de ~94 ms entre frames |
| `N_BINS` | 512 | bins de frequência (o bin de Nyquist é descartado) |
| `PATCH_FRAMES` | 128 | frames por recorte (~12 s) |

U-Net: 6 blocos de encoder (conv 5×5, passo 2, BatchNorm, LeakyReLU 0,2; 16→512 canais),
6 de decoder (conv. transposta 5×5, passo 2, BatchNorm, ReLU, dropout 0,5 em d1–d3) e sigmoide
na saída. 9,82 M de parâmetros com skips e 8,73 M sem (~40 MB em float32). Perda L1 entre
M ⊙ |X| e |V|, normalizados pelo máximo de |X| em cada recorte; Adam com lr 1e-4, lote 16.

---

## 5. O que foi implementado pelo grupo × o que vem de bibliotecas

| Componente | Implementado pelo grupo | Biblioteca |
|---|---|---|
| STFT/ISTFT com descarte do bin de Nyquist (`src/tf.py`) | invólucro, convenções de formato | `torch.stft` / `torch.istft` |
| Leitura, mono, reamostragem (`src/audio_io.py`) | conversões e invólucros | `soundfile`, `librosa` (soxr), `ffmpeg` |
| Preparação do MUSDB18 (`scripts/prepare_data.py`) | mixtura linear, formato `.npz` | `musdb` (leitura dos stems) |
| Dataset com recortes e aumento de dados (`src/data.py`) | **sim, todo** | `torch.utils.data` |
| NMF-KL e separação supervisionada (`src/nmf.py`) | **sim, do zero** (regras multiplicativas, máscara de Wiener) | só NumPy |
| IRM (`src/oracle.py`) | **sim** | — |
| U-Net com/sem skips (`src/unet.py`) | **sim** (arquitetura) | camadas do PyTorch |
| Laço de treino, validação, early stopping (`scripts/train_unet.py`) | **sim** (PyTorch puro, sem Lightning) | `torch` |
| Inferência em blocos com costura (`src/separate.py`, `separar.py`) | **sim** | — |
| Métricas SDR/SIR/SAR (`src/metrics.py`) | agregação (medianas, janelas silenciosas) | `museval` (BSS Eval v4) |
| Open-Unmix (`scripts/run_openunmix.py`) | só o invólucro de inferência | `openunmix` (modelo e pesos pré-treinados) |
| Figuras e tabela (`scripts/make_figures.py`) | **sim** | `matplotlib` |

---

## 6. Estrutura

```
configs/unet.yaml         hiperparâmetros (um único lugar)
src/                      biblioteca: config, áudio, STFT, dados, U-Net, NMF, IRM, inferência, métricas
scripts/                  prepare_data, fit_nmf, train_unet, run_openunmix, evaluate, make_figures, make_zip.sh
separar.py                CLI de separação
notebooks/                01_exploracao (máscaras e escuta), 02_treino_colab; gerados por build_notebooks.py
tests/                    pytest (STFT, áudio, dados, NMF/IRM, U-Net, inferência)
checkpoints/              unet_best.pt, unet_noskip_best.pt, nmf_dicts.npz
results/                  CSVs de métricas, figuras, tabela LaTeX, áudios de exemplo
```

Gerar o zip de entrega: `bash scripts/make_zip.sh NUMERO_DO_GRUPO [relatorio.pdf]`.

## Referências

- Jansson et al. (2017). *Singing Voice Separation with Deep U-Net Convolutional Networks*. ISMIR.
- Lee & Seung (2001). *Algorithms for Non-negative Matrix Factorization*. NeurIPS.
- Stöter, Liutkus & Ito (2018). *The 2018 Signal Separation Evaluation Campaign*. LVA/ICA.
- Stöter et al. (2019). *Open-Unmix – A Reference Implementation for Music Source Separation*. JOSS.
- Rafii et al. (2017). *The MUSDB18 corpus for music separation*. Zenodo.
