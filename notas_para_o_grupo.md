# Notas para o grupo

Observações e perguntas sobre resultados, para o grupo verificar e interpretar.
Nada aqui é texto pronto para o relatório.

## Fase 1

- Para verificar: o artigo (Jansson et al., 2017, seção 3.1.2) diz que 128 frames são
  "roughly 11 seconds". Com HOP = 768 a 8192 Hz, 128 frames correspondem a
  128 × 768 / 8192 = 12,0 s, e um recorte de 127 × 768 = 97 536 amostras dura 11,9 s.
  Vale decidir qual número citar no relatório.
- Pergunta: no teste de ida e volta da STFT, o erro relativo com ruído branco fica perto de
  4% (medido: 3,9%) e, num sinal sem conteúdo perto de 4096 Hz, fica em 1,6e-6 longe das
  pontas (2,9e-4 no sinal inteiro, por causa da extensão por reflexão nas pontas). Isso merece uma frase
  no relatório sobre o descarte do bin de Nyquist?

## Fase 4 (U-Net)

- Para verificar: no teste de overfit num único recorte, a perda não chega a zero. Num recorte
  testado, ~9% dos bins têm |V| > |X| (voz e acompanhamento se cancelam), e nenhuma máscara em
  [0, 1] alcança o alvo nesses bins. Piso medido: 0,000384; a perda chegou a 0,000522 (sem dropout,
  lr 1e-3, 1500 passos). Pergunta: isso tem a ver com a IRM ser "teto" dos métodos que reaproveitam
  a fase da mixtura?
- Observação: o artigo não informa lr, tamanho do lote nem número de passos; os valores do plano
  (1e-4, 16, 60 000) são escolha nossa.

## Fase 6 (avaliação)

- O Open-Unmix vê o áudio a 44,1 kHz estéreo e é avaliado depois de reduzido a 8192 Hz mono;
  os outros métodos só veem o áudio reduzido. A comparação é referência, não disputa justa.
- A entrada do Open-Unmix é a soma linear das fontes (não a mixtura "master" com AAC). Vale citar?
- Músicas com voz silenciosa em todas as janelas dão SDR = NaN para a voz e ficam fora da
  mediana (coluna `n_tracks` de `metrics_summary.csv`). Nos trechos de 7 s isso não aconteceu.

## Avaliação no MUSDB18 completo: filtro do BSS Eval

- Fato: com o filtro padrão do museval (512 amostras), nas músicas inteiras a 8192 Hz o SDR
  saía maior que o SIR em ~95% das janelas (IRM, voz: SDR 9,3, SIR −7,4, SAR 0,7 dB numa
  música). Pela definição, SDR ≤ SIR quando interferência e artefatos são ortogonais.
  Nos trechos de 7 s isso não aparecia.
- Mudança (aprovada pelo usuário em 2026-12-12): filtro de 95 amostras (= 512 × 8192/44100,
  a mesma duração de 11,6 ms do padrão a 44,1 kHz). O SDR não muda; SIR e SAR ficam coerentes
  (mesma música: SIR 16,6, SAR 10,1). Com v3 (filtros por janela) também ficam coerentes.
- Pergunta: por que o filtro longo, calculado uma vez para a música inteira (v4), quebra a
  ortogonalidade dentro de cada janela? Vale uma frase no relatório sobre essa adaptação?

## Avaliação completa (2026-12-12): observações a verificar

- Open-Unmix processado em trechos de 30 s (ver README). Nas 14 músicas processadas também
  inteiras (guardadas em `logs_eval/openunmix_musica_inteira/`), a diferença entre as duas
  versões ficou 20–29 dB abaixo do sinal. Vale citar?
- Com o filtro de 95 amostras, 22 das 500 linhas de `metrics_per_track.csv` têm mediana do SDR
  maior que a do SIR (por mais de 0,5 dB). As medianas vêm de janelas diferentes; conferir se
  isso explica.
- Fig. de máscaras (`results/figures/mascaras.pdf`, BKS - Bulldozer, 276–288 s): a máscara da
  U-Net fica perto de 1 numa faixa estreita no topo (~4 kHz), em todo o trecho. Pergunta: o
  que a U-Net aprendeu ali? Ela aparece nos outros exemplos?
- Boxplot: há músicas muito abaixo das outras (até −65 dB na NMF, ~−27 dB em U-Net e
  Open-Unmix). Quais são, e o que elas têm em comum? A escala do eixo fica achatada por causa delas.
