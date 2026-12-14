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

**Máquina com GPU NVIDIA (para treinar):** o mesmo par de versões, no build CUDA 12.8 (usado
nos treinos oficiais, numa RTX 4050 Laptop de 6 GB):

```bash
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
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
  `--checkpoint` escolhe outro arquivo (ex.: `checkpoints/unet_noskip_best.pt`).
- Exemplo pronto em `exemplo_separacao/` (*Al James - Schoolboy Facination*, música de teste
  inteira, 3 min 20 s): mixtura e voz originais e a separação da U-Net. Os arquivos da raiz da pasta vêm dos
  pesos do treino na CPU; os de `exemplo_separacao/gpu/`, dos pesos oficiais (GPU).
  `exemplo_separacao/openunmix/` tem a mesma música separada pelo Open-Unmix (`umxhq`, trechos
  de 30 s como na avaliação): `voz.wav` e `acompanhamento.wav` na saída nativa do modelo
  (44,1 kHz, estéreo) e `*_8k.wav` reduzidos a 8192 Hz mono, para comparar com a U-Net.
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
python scripts/train_unet.py --data data/processed --amp               # com skips
python scripts/train_unet.py --data data/processed --amp --no-skips    # ablação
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

Medidos num notebook com CPU de 16 núcleos e GPU RTX 4050 Laptop (6 GB). Logs em `logs_full/`
(CPU), `logs_gpu/` (treino na GPU) e `logs_eval/` (Open-Unmix e avaliação).

| Etapa | CPU (16 núcleos) | GPU (RTX 4050, 6 GB) |
|---|---|---|
| `prepare_data.py` (MUSDB18 completo, 150 músicas, 9,8 h de áudio) | 7 min 31 s | — (limitado pelo ffmpeg) |
| `fit_nmf.py` | 17 min 26 s | — (NumPy, CPU) |
| `train_unet.py`, por passo (lote 16) | 0,36 s (0,52 s com dois treinos em paralelo) | 0,019 s com `--amp` (0,031 s em fp32) |
| `train_unet.py`, 60 000 passos | não concluído (interrompido; ~6 h 23 min até 42 000 passos) | 19,9 min (com skips), 18,0 min (sem) |
| `run_openunmix.py` (50 músicas, trechos de 30 s) | não medido (a música inteira estourou a RAM) | 4 min 45 s |
| `evaluate.py`, estimativas + métricas (IRM, NMF e as duas U-Nets) | 9 min 47 s | — |
| `evaluate.py`, só métricas (5 métodos × 50 músicas, estimativas em cache, 4 processos) | 1 min 37 s | — |
| `separar.py`, música de 3 min | ~1 s (U-Net), ~5 s (NMF) | — |

### 3.6 Resultados

Mediana sobre as 50 músicas de teste das métricas BSS Eval v4, em dB (a 8192 Hz, mono;
`results/summary_table.tex`, por música em `results/metrics_per_track.csv`):

| Método | Voz: SDR | SIR | SAR | Acomp.: SDR | SIR | SAR |
|---|---|---|---|---|---|---|
| IRM (oráculo) | 8,68 | 19,92 | 8,92 | 15,34 | 21,36 | 16,34 |
| Open-Unmix (`umxhq`) | 6,57 | 16,34 | 7,11 | 13,44 | 20,57 | 14,44 |
| U-Net | 3,92 | 12,26 | 3,95 | 10,58 | 16,25 | 12,44 |
| U-Net sem skips | 2,91 | 10,98 | 2,85 | 9,29 | 13,05 | 12,84 |
| NMF supervisionada | 2,07 | 4,41 | 1,74 | 7,96 | 9,39 | 12,96 |

Áudios de 15 s de todos os métodos em `results/audio_examples/` (lista em `exemplos.csv`).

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


## 6. Estrutura

```
configs/unet.yaml         hiperparâmetros (um único lugar)
src/                      biblioteca: config, áudio, STFT, dados, U-Net, NMF, IRM, inferência, métricas
scripts/                  prepare_data, fit_nmf, train_unet, run_openunmix, evaluate, make_figures, make_zip.sh
separar.py                CLI de separação
notebooks/                01_exploracao (máscaras e escuta), 02_treino_colab; gerados por build_notebooks.py
tests/                    pytest (STFT, áudio, dados, NMF/IRM, U-Net, inferência)
checkpoints/              unet_best.pt, unet_noskip_best.pt, nmf_dicts.npz (oficiais);
                          gpu/ (cópia dos oficiais) e cpu/ (treino interrompido na CPU)
results/                  CSVs de métricas, figuras, tabela LaTeX, áudios de exemplo
relatorio/                relatório em LaTeX (template IEEE: ieeeconf.cls, IEEEtran.bst, refs.bib)
exemplo_separacao/        exemplo de separação de uma música de teste (seção 2)
logs_full/, logs_gpu/, logs_eval/   saídas de terminal e tempos das rodadas completas
notas_para_o_grupo.md     observações e perguntas para o grupo
AI_USAGE_LOG.md           registro do uso de IA generativa, sessão a sessão
```

### Relatório

```bash
cd relatorio && latexmk -pdf relatorio.tex
```

O `.tex` lê a tabela e as figuras de `\resdir` (`\resdir/summary_table.tex` e
`\resdir/figures/`). Dentro deste repositório, `\resdir` deve ser `../results`; numa pasta única
(como no Overleaf), com uma cópia de `results/` ao lado do `.tex`, deve ser `results`. Limite do
roteiro: 6 páginas.

### Zip de entrega

`bash scripts/make_zip.sh NUMERO_DO_GRUPO relatorio/relatorio.pdf`. O zip leva o código, os
checkpoints oficiais, `results/` (sem `estimates/`, `metrics_cache/` e `smoke_*`) e o PDF. Sem o
2º argumento, o script só procura `relatorio*.pdf` na raiz do repositório.

## Referências

- Jansson et al. (2017). *Singing Voice Separation with Deep U-Net Convolutional Networks*. ISMIR.
- Ronneberger, Fischer & Brox (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
- Lee & Seung (2001). *Algorithms for Non-negative Matrix Factorization*. NeurIPS.
- Smaragdis, Raj & Shashanka (2007). *Supervised and Semi-supervised Separation of Sounds from Single-Channel Mixtures*. ICA.
- Vincent, Gribonval & Févotte (2006). *Performance Measurement in Blind Audio Source Separation*. IEEE TASLP.
- Kingma & Ba (2015). *Adam: A Method for Stochastic Optimization*. ICLR.
- Stöter, Liutkus & Ito (2018). *The 2018 Signal Separation Evaluation Campaign*. LVA/ICA.
- Stöter et al. (2019). *Open-Unmix – A Reference Implementation for Music Source Separation*. JOSS.
- Rafii et al. (2017). *The MUSDB18 corpus for music separation*. Zenodo.
