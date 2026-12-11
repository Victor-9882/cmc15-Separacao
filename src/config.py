"""Carrega o arquivo de configuração YAML e expõe as constantes de áudio.

Uso típico:
    from src.config import SR, N_FFT, HOP
    cfg = load_config()            # dicionário completo (audio, model, train, nmf)
"""

from pathlib import Path

import yaml

# Raiz do repositório: a pasta acima de src/.
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "unet.yaml"


def load_config(path=None) -> dict:
    """Lê um arquivo YAML de configuração.

    Entrada:
        path: caminho do YAML (str ou Path). Se None, usa configs/unet.yaml.
    Saída:
        dict com as seções 'audio', 'model', 'train' e 'nmf'.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Constantes de áudio lidas da configuração padrão. Ficam como constantes de
# módulo porque a STFT, os dados e a inferência precisam usar exatamente os
# mesmos valores; mudá-las exige editar o YAML (um único lugar).
_audio = load_config()["audio"]
SR: int = int(_audio["sr"])                      # 8192 Hz
N_FFT: int = int(_audio["n_fft"])                # 1024 amostras
HOP: int = int(_audio["hop"])                    # 768 amostras
N_BINS: int = int(_audio["n_bins"])              # 512 bins (sem Nyquist)
PATCH_FRAMES: int = int(_audio["patch_frames"])  # 128 frames por recorte

# Coerência entre os valores: a STFT tem N_FFT/2 + 1 bins e descartamos 1.
assert N_BINS == N_FFT // 2, "n_bins deve ser n_fft/2 (STFT sem o bin de Nyquist)"
