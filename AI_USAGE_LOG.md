# Registro de uso de IA

Insumo factual para o grupo escrever a seção "Uso de IA Generativa" do relatório.
Uma entrada por sessão.

---

## 2026-12-10 · Fase 1 (estrutura, ambiente e STFT/ISTFT)

**Ferramenta:** Claude Code (modelo Claude Opus 5.5), seguindo o `Plano.md`.

**Gerado pela IA**
- Estrutura de pastas do repositório (seção 3 do plano), `requirements.txt`, `pytest.ini`.
- `configs/unet.yaml`: copiado do plano, sem alteração de valores.
- `src/config.py`: leitura do YAML e constantes `SR`, `N_FFT`, `HOP`, `N_BINS`, `PATCH_FRAMES`,
  com uma verificação de que `N_BINS == N_FFT / 2`.
- `src/audio_io.py`: `to_mono`, `resample` (librosa + soxr_hq), `load_wav`, `save_wav`.
- `src/tf.py`: `stft`/`istft` baseados no código do plano.
- `tests/test_tf.py` (5 testes) e `tests/test_audio_io.py` (4 testes, extra: não pedido pelo plano).
- `README.md` inicial e `notas_para_o_grupo.md`.

**Mudanças em relação ao código do plano**
- `src/tf.py`: a janela é convertida também para o `dtype` do sinal (`WIN.to(device, dtype)`),
  não só para o dispositivo, para funcionar com float64. Passa `center=True` explicitamente
  (já é o padrão do torch) para deixar visível de onde vem a contagem de frames.
- `save_wav` grava WAV em float 32 bits por padrão (sem corte em ±1 e sem perda de precisão);
  `subtype='PCM_16'` fica disponível como opção.

**Conferência com o artigo (Jansson et al., 2017, seção 3.1.2)**
- Conferem com o plano: 8192 Hz; janela 1024 e salto 768; recortes de 128 frames; conv 5×5
  com stride 2, batch norm e LeakyReLU 0,2 no encoder; deconv 5×5 stride 2, batch norm, ReLU
  e dropout de 50% nas três primeiras camadas do decoder; sigmoide na saída; perda L1,1
  entre máscara × mixtura e alvo; otimizador Adam; magnitudes normalizadas para [0, 1].
- A Figura 1 do artigo mostra entrada 512×128 e os tamanhos por camada da tabela da Fase 4
  do plano. O descarte do bin de Nyquist não é dito no texto; o 512 só aparece na figura.
- **Não informados no artigo:** taxa de aprendizado, tamanho do lote, número de épocas ou
  passos. Os valores do plano (lr 1e-4, lote 16, 60 000 passos) ficam como escolha do grupo.
- Diferença de texto: o artigo diz que 128 frames são "roughly 11 seconds"; o cálculo dá
  12,0 s (128 × 768 / 8192). Nenhum valor foi alterado; anotado em `notas_para_o_grupo.md`.

**Sugerido mas não aceito / corrigido durante a sessão**
- A primeira versão do teste de ida e volta num sinal sem conteúdo perto de Nyquist exigia
  erro relativo < 1e-4 no sinal inteiro e falhou (medido: 2,9e-4). Investigação: longe das
  pontas o erro é 1,6e-6; o excesso vem da extensão por reflexão nas pontas (`center=True`).
  O teste foi corrigido para medir o miolo (< 1e-5) e o sinal inteiro (< 1e-3).

**Testes que validaram o código** (`pytest`, 9 de 9 passando)
- Ida e volta com ruído branco: erro relativo medido 3,9% (tolerância 5%), causado pelo
  bin de Nyquist zerado.
- Ida e volta com soma de senoides (220, 1000 e 3000 Hz): erro de 1,6e-6 longe das pontas.
- 127 × 768 amostras → formato (batch, 512, 128).
- `istft` devolve exatamente `length` amostras (10 001).
- Seno de 440 Hz → pico no bin 55.
- `to_mono`, `resample` (44,1 kHz → 8192 Hz), gravação e leitura de WAV.

**Ambiente usado nos testes:** Python 3.12.3, torch 2.15.0+cpu, librosa 1.0.1,
soundfile 0.14.0, numpy 2.5.5, num `.venv` local (máquina sem GPU). `musdb`, `museval` e
`openunmix` ainda não foram instalados: só são necessários a partir da Fase 2.

---

## 2026-12-10 · Fases 2 a 8 (com os trechos de 7 s, enquanto o MUSDB18 completo baixa)

**Ferramenta:** Claude Code (Claude Opus 5.5). O grupo autorizou seguir pelas fases sem parar
para aprovação a cada uma ("vá implementando tudo o que der enquanto o dataset baixa").

**Ambiente (mudanças)**
- `torch` rebaixado de 2.15.0 para **2.11.0+cpu**, junto com `torchaudio==2.11.0+cpu`: o
  `openunmix` depende do `torchaudio`, cuja versão mais recente (2.11.x) não funciona com o
  torch 2.15 (erro ao carregar `libcudart.so.13`). Os 9 testes da Fase 1 passaram de novo.
- Instalados `musdb` 0.4.3, `museval`, `openunmix` 1.3.0, `ipykernel`/`nbconvert` (notebooks).
- Trechos de 7 s baixados para `data/musdb18-7/` (dentro do projeto, não em `~/MUSDB18`);
  pesos do Open-Unmix em `data/torch_hub/` (não em `~/.cache`).

**Gerado pela IA**
- Fase 2: `scripts/prepare_data.py`, `src/data.py` (`SeparationDataset`), `tests/test_data.py` (6 testes).
- Fase 3: `src/oracle.py`, `src/nmf.py` (NMF-KL do zero, regras de Lee & Seung, normalização de W),
  `scripts/fit_nmf.py`, `tests/test_nmf.py` (7 testes), `notebooks/01_exploracao.ipynb`.
- Fase 4: `src/unet.py`, `scripts/train_unet.py`, `tests/test_unet.py` (6 testes),
  `notebooks/02_treino_colab.ipynb`. Os dois notebooks são gerados por `notebooks/build_notebooks.py`.
- Fase 5: `src/separate.py`, `separar.py`, `tests/test_separate.py` (13 testes).
- Fase 6: `src/metrics.py`, `scripts/run_openunmix.py`, `scripts/evaluate.py`.
- Fase 7: `scripts/make_figures.py` (paleta validada para daltonismo com um script de checagem).
- Fase 8: `README.md` completo, `scripts/make_zip.sh`.

**Decisões tomadas pela IA (o grupo deve revisar)**
1. **Músicas mais curtas que o recorte são completadas com zeros.** Os trechos de 7 s têm
   ~56 000 amostras, menos que as 97 536 do recorte de 128 frames. Alternativa descartada:
   usar `patch_frames` menor na prototipagem (mudaria a arquitetura).
2. **O alvo do treino com aumento de dados é `g_v * vocals`** (a voz que está de fato na
   mixtura remixada), não a voz original.
3. **Validação:** recortes consecutivos sem sobreposição cobrindo cada música inteira
   (determinístico, sem sorteio).
4. **No treino, a música é sorteada uniformemente** (não proporcional à duração), como no plano.
5. **NMF:** colunas de W normalizadas para somar 1 (norma L1, natural para a divergência KL) e
   H multiplicado pelo mesmo fator; float64 nas contas.
6. **Entrada do Open-Unmix:** soma linear das fontes a 44,1 kHz estéreo (e não a mixtura
   "master" com AAC), para que ele receba a mesma mixtura dos outros métodos antes da redução.
7. **Checkpoints:** `*_best.pt` só com os pesos (~40 MB); `*_last.pt` com o otimizador (~118 MB, para `--resume`).
8. **WAV em float 32 bits** em `save_wav` (sem corte em ±1).
9. **`evaluate.py`** guarda a "origem" (checkpoint + data de modificação) em cada estimativa
   cacheada e recalcula se o checkpoint mudar.
10. O `make_zip.sh` deixa de fora `AI_USAGE_LOG.md` e `notas_para_o_grupo.md` (arquivos internos).

**Bugs encontrados e corrigidos durante a sessão**
- **Fim do sinal zerado na ISTFT.** Com `center=True`, a STFT tem `1 + n // HOP` frames e a ISTFT
  só cobre `(n // HOP) * HOP` amostras: as últimas `n % HOP` amostras (até 94 ms) voltavam como
  zero. Apareceu como aviso do torch ao rodar `separar.py` numa música de 3 min. Correção: `stft`
  completa o sinal com zeros até um múltiplo de HOP (127 * HOP amostras continuam dando 128
  frames). Novo teste: `test_final_do_sinal_e_reconstruido`.
- **m4a não abria**: o librosa 1.0 não recorre mais ao ffmpeg. Criado `load_with_ffmpeg` em `src/audio_io.py`.
- **Figuras:** `set_xticklabels([])` num eixo compartilhado apagava os rótulos de tempo de todos
  os painéis; trocado por `tick_params(labelbottom=False)`. Títulos e legendas sobrepostos ajustados.
- Uma linha sem sentido (`nn.Dropout2d(...) if False else nn.Dropout(...)`) gerada na primeira
  versão da U-Net foi removida antes de qualquer teste.

**Teste de sanidade da U-Net (overfit num recorte): o critério do plano não se aplica literalmente.**
O plano diz que a perda deve ir "quase a zero". Ela não vai, e isso não é bug: a máscara está
em [0, 1], então M ⊙ |X| ≤ |X|, e em ~9% dos bins do recorte testado |V| > |X| (voz e
acompanhamento se cancelam parcialmente). A melhor máscara possível dá perda 0,000384 nesse
recorte. Medido (perda inicial 0,006782):
- config. padrão (dropout 0,5, lr 1e-4), 400 passos: 0,001494 (82,6% do caminho até o piso);
  1500 passos: 0,000784;
- sem dropout, lr 1e-3, 1500 passos: 0,000522.
O `--overfit-one` passou a calcular e imprimir esse piso.

**Testes que validaram o código:** `pytest` com 42 de 42 passando (no `.venv` e num venv limpo
criado só com `requirements.txt`). Execuções de ponta a ponta com os trechos de 7 s:
`prepare_data.py` (144 músicas: 80 train, 14 valid, 50 test; o preview não tem 6 das 86 de
treino), `fit_nmf.py`, treino curto das duas variantes (com `--resume`), `evaluate.py` (4
métodos; cache conferido), `make_figures.py`, notebook 01 executado, `separar.py` em mp3 e m4a
de 3 min (~0,6 s na U-Net) e no venv limpo só com o checkpoint, `make_zip.sh`.

**Tempos medidos (CPU de 16 núcleos):** U-Net, lote 16: 0,36 s/passo sozinha; 0,52 s (com skips)
e 0,43 s (sem skips) com os dois treinos em paralelo, 8 threads cada.
