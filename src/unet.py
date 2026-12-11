"""U-Net para estimar a máscara da voz (Jansson et al., 2017).

Entrada: magnitude normalizada da mixtura, (B, 1, 512, 128).
Saída: máscara M em [0, 1], (B, 1, 512, 128). A voz estimada é M ⊙ |X|.

Encoder: 6 blocos Conv2d(k=5, s=2, p=2) -> BatchNorm -> LeakyReLU(0,2).
Cada bloco reduz freq. e tempo pela metade e aumenta os canais:
    (1, 512, 128) -> e1 (16, 256, 64) -> e2 (32, 128, 32) -> e3 (64, 64, 16)
    -> e4 (128, 32, 8) -> e5 (256, 16, 4) -> e6 (512, 8, 2)

Decoder: 6 blocos ConvTranspose2d(k=5, s=2, p=2, output_padding=1) -> BatchNorm
-> ReLU (dropout de 0,5 em d1-d3). Cada bloco dobra freq. e tempo. Com skip
connections, a saída de cada bloco é concatenada (no eixo dos canais) com a
saída do bloco do encoder de mesmo tamanho antes de entrar no próximo bloco.
O último bloco (d6) não tem BatchNorm e usa sigmoide.

Com use_skips=False (ablação), não há concatenação: o decoder só vê o gargalo.
"""

import torch
from torch import nn


def _encoder_block(c_in, c_out, kernel, stride, slope):
    """Conv2d com stride 2 (reduz pela metade) -> BatchNorm -> LeakyReLU."""
    pad = kernel // 2  # p = 2 com k = 5: saída = ceil(entrada / 2)
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=pad),
        nn.BatchNorm2d(c_out),
        nn.LeakyReLU(slope),
    )


def _decoder_block(c_in, c_out, kernel, stride, dropout):
    """ConvTranspose2d com stride 2 (dobra o tamanho) -> BatchNorm -> ReLU [-> Dropout]."""
    pad = kernel // 2
    layers = [
        # output_padding=1 faz a saída ter exatamente o dobro: (n-1)*2 - 2*2 + 5 + 1 = 2n.
        nn.ConvTranspose2d(c_in, c_out, kernel, stride=stride, padding=pad, output_padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
    ]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))  # zera elementos ao acaso só no treino
    return nn.Sequential(*layers)


class UNet(nn.Module):
    """U-Net de 6 níveis que devolve uma máscara em [0, 1].

    Parâmetros do construtor (valores padrão = configs/unet.yaml):
        channels: canais de saída de e1..e6.
        kernel, stride: tamanho do kernel e passo das convoluções.
        leaky_slope: inclinação da LeakyReLU do encoder.
        dropout: taxa de dropout nos 3 primeiros blocos do decoder.
        use_skips: liga/desliga as skip connections (ablação).

    forward(x): x (B, 1, F, T) com F e T divisíveis por 2^6 -> M (B, 1, F, T).
    """

    def __init__(self, channels=(16, 32, 64, 128, 256, 512), kernel=5, stride=2,
                 leaky_slope=0.2, dropout=0.5, use_skips=True):
        super().__init__()
        self.use_skips = use_skips
        chs = list(channels)
        n = len(chs)

        # Encoder: 1 -> 16 -> 32 -> ... -> 512.
        enc_in = [1] + chs[:-1]
        self.encoder = nn.ModuleList(
            [_encoder_block(enc_in[i], chs[i], kernel, stride, leaky_slope) for i in range(n)])

        # Decoder: canais de saída 256, 128, 64, 32, 16 e, no último bloco, 1.
        dec_out = chs[-2::-1] + [1]        # [256, 128, 64, 32, 16, 1]
        self.decoder = nn.ModuleList()
        for i in range(n):
            if i == 0:
                c_in = chs[-1]             # d1 recebe o gargalo e6 (512 canais)
            elif use_skips:
                c_in = dec_out[i - 1] * 2  # saída do bloco anterior ⊕ encoder de mesmo tamanho
            else:
                c_in = dec_out[i - 1]
            if i < n - 1:
                drop = dropout if i < 3 else 0.0   # dropout só em d1, d2, d3
                self.decoder.append(_decoder_block(c_in, dec_out[i], kernel, stride, drop))
            else:
                # d6: sem BatchNorm; a sigmoide é aplicada no forward.
                self.decoder.append(nn.ConvTranspose2d(c_in, 1, kernel, stride=stride,
                                                       padding=kernel // 2, output_padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, F, T) magnitude normalizada. Saída: máscara (B, 1, F, T) em [0, 1]."""
        skips = []
        h = x
        for block in self.encoder:
            h = block(h)
            skips.append(h)                # e1, ..., e6
        # skips[-1] é o próprio gargalo (e6), que entra direto em d1.
        for i, block in enumerate(self.decoder):
            if i > 0 and self.use_skips:
                # Concatena com o encoder de mesmo tamanho: d1 ⊕ e5, d2 ⊕ e4, ..., d5 ⊕ e1.
                h = torch.cat([h, skips[-1 - i]], dim=1)
            h = block(h)
        return torch.sigmoid(h)


def build_unet(model_cfg: dict, use_skips=None) -> UNet:
    """Cria a U-Net a partir da seção 'model' do YAML.

    Entrada:
        model_cfg: dict com channels, kernel, stride, leaky_slope, dropout, use_skips.
        use_skips: se não for None, sobrescreve model_cfg['use_skips'].
    Saída:
        UNet.
    """
    skips = model_cfg["use_skips"] if use_skips is None else use_skips
    return UNet(channels=model_cfg["channels"], kernel=model_cfg["kernel"],
                stride=model_cfg["stride"], leaky_slope=model_cfg["leaky_slope"],
                dropout=model_cfg["dropout"], use_skips=skips)


def normalize(mag: torch.Tensor, eps: float = 1e-8):
    """Normaliza cada recorte pelo próprio máximo (entrada da U-Net em [0, 1]).

    Entrada:
        mag: (B, F, T) magnitude da mixtura.
    Saída:
        (mag / s, s), com s = max(|X|) + eps por recorte, formato (B, 1, 1).
        No treino o alvo |V| é dividido pelo mesmo s; na inferência, a
        magnitude estimada M * |X| já está na escala original (M é adimensional).
    """
    s = mag.amax(dim=(-2, -1), keepdim=True) + eps
    return mag / s, s


def count_parameters(model: nn.Module) -> int:
    """Número de parâmetros treináveis do modelo."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
