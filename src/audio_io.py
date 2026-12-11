"""Leitura e gravação de áudio, conversão para mono e reamostragem.

Convenção: sinais são arrays NumPy float32. Sinais mono têm formato
(amostras,) e sinais multicanal têm formato (amostras, canais), que é o
formato devolvido pelo soundfile.
"""

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def to_mono(x: np.ndarray) -> np.ndarray:
    """Converte para mono pela média dos canais.

    Entrada:
        x: (amostras, canais) ou (amostras,). Se já for 1-D, volta inalterado.
    Saída:
        (amostras,) float32.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x
    if x.ndim != 2:
        raise ValueError(f"esperado (amostras,) ou (amostras, canais), veio {x.shape}")
    return x.mean(axis=1).astype(np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Reamostra um sinal mono de sr_in para sr_out Hz.

    Usa librosa.resample com o reamostrador soxr (alta qualidade, com filtro
    anti-aliasing: ao descer para 8192 Hz, o conteúdo acima de 4096 Hz é removido).

    Entrada:
        x: (amostras,) float32.
        sr_in, sr_out: taxas de amostragem em Hz.
    Saída:
        (round(amostras * sr_out / sr_in),) float32. Se sr_in == sr_out, devolve x.
    """
    x = np.asarray(x, dtype=np.float32)
    if sr_in == sr_out:
        return x
    y = librosa.resample(x, orig_sr=sr_in, target_sr=sr_out, res_type="soxr_hq")
    return y.astype(np.float32)


def load_wav(path, sr: int) -> np.ndarray:
    """Lê um arquivo de áudio, converte para mono e reamostra para sr Hz.

    Entrada:
        path: caminho do arquivo (qualquer formato que o soundfile leia).
        sr: taxa de amostragem desejada em Hz.
    Saída:
        (amostras,) float32 a sr Hz.
    """
    # always_2d=True garante formato (amostras, canais) mesmo para arquivos mono.
    x, sr_file = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(to_mono(x), sr_file, sr)


def load_with_ffmpeg(path, sr: int) -> np.ndarray:
    """Lê formatos que o soundfile não abre (m4a, aac, mp4...) usando o ffmpeg.

    O ffmpeg decodifica para float32 entrelaçado na taxa original; a conversão
    para mono e a reamostragem são as mesmas de load_wav.

    Entrada:
        path: arquivo de áudio; sr: taxa desejada em Hz.
    Saída:
        (amostras,) float32 a sr Hz.
    """
    import json
    import subprocess

    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=sample_rate,channels", "-of", "json", str(path)],
        capture_output=True, check=True, text=True).stdout)["streams"][0]
    sr_file, channels = int(info["sample_rate"]), int(info["channels"])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le", "-"],
        capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.float32).reshape(-1, channels)  # (amostras, canais)
    return resample(to_mono(x), sr_file, sr)


def load_audio(path, sr: int) -> np.ndarray:
    """Lê qualquer formato de áudio: tenta o soundfile e, se falhar, o ffmpeg.

    Saída:
        (amostras,) float32, mono, a sr Hz.
    """
    try:
        return load_wav(path, sr)
    except Exception:
        return load_with_ffmpeg(path, sr)


def save_wav(path, x: np.ndarray, sr: int, subtype: str = "FLOAT") -> None:
    """Grava um sinal mono num arquivo WAV, criando as pastas necessárias.

    Entrada:
        path: caminho de saída (.wav).
        x: (amostras,) float32.
        sr: taxa de amostragem em Hz.
        subtype: formato das amostras. O padrão 'FLOAT' (32 bits) não corta
            valores fora de [-1, 1] e não perde precisão, o que importa ao
            cachear estimativas para a avaliação. Use 'PCM_16' para arquivos menores.
    Saída:
        nenhuma (escreve o arquivo).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype=np.float32), sr, subtype=subtype)
