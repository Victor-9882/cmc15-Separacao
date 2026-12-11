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
