"""Treina a U-Net (com ou sem skip connections).

Laço de treino, a cada passo:
    formas de onda (mix, vocals) -> STFT (na GPU, se houver) -> normalização
    pelo máximo de |X| de cada recorte -> M = U-Net(|X|/s) ->
    perda L1 entre M ⊙ |X|/s e |V|/s -> Adam.

A cada `eval_every` passos: perda no conjunto de validação (recortes fixos).
Salva {variante}_best.pt quando a validação melhora e {variante}_last.pt sempre.
Para depois de `patience` avaliações sem melhora (early stopping) ou em max_steps.
Registra as perdas em results/train_log_{variante}.csv.

Variantes: 'unet' (com skips) e 'unet_noskip' (--no-skips, ablação).

Uso:
    python scripts/train_unet.py --data data/processed
    python scripts/train_unet.py --data data/processed --no-skips
    python scripts/train_unet.py --data data/processed --resume          # continua do _last.pt
    python scripts/train_unet.py --data data/processed --overfit-one 500 # teste de sanidade
"""

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.data import SeparationDataset, load_split  # noqa: E402
from src.tf import stft  # noqa: E402
from src.unet import build_unet, count_parameters, normalize  # noqa: E402


def set_seed(seed: int):
    """Fixa as sementes de random, numpy e torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batch_loss(model, mix, vocals, device, amp=False):
    """Perda L1 de um lote.

    Entrada:
        mix, vocals: (B, amostras) formas de onda.
    Saída:
        escalar: média de |M ⊙ |X|/s - |V|/s| sobre todos os bins.
    """
    mix, vocals = mix.to(device, non_blocking=True), vocals.to(device, non_blocking=True)
    with torch.no_grad():
        mag_x, _ = stft(mix)              # (B, 512, 128)
        mag_v, _ = stft(vocals)
        x_norm, s = normalize(mag_x)      # s: (B, 1, 1), máximo de cada recorte
        v_norm = mag_v / s                # alvo na mesma escala da entrada
    with torch.autocast(device_type=device.type, enabled=amp):
        M = model(x_norm.unsqueeze(1))    # (B, 1, 512, 128)
        loss = torch.nn.functional.l1_loss(M.squeeze(1).float() * x_norm, v_norm)
    return loss


@torch.no_grad()
def evaluate(model, loader, device):
    """Perda L1 média no conjunto de validação (média ponderada por exemplo)."""
    model.eval()
    total, count = 0.0, 0
    for mix, vocals in loader:
        loss = batch_loss(model, mix, vocals, device)
        total += loss.item() * len(mix)
        count += len(mix)
    model.train()
    return total / max(count, 1)


def save_checkpoint(path, model, cfg, use_skips, step, val_loss, optimizer=None, extra=None):
    """Salva os pesos e o que é preciso para recriar o modelo na inferência.

    O _best.pt leva só os pesos (~40 MB); o _last.pt leva também o estado do
    otimizador (para --resume).
    """
    ckpt = {
        "model": model.state_dict(),
        "model_cfg": {**cfg["model"], "use_skips": use_skips},
        "audio_cfg": cfg["audio"],
        "step": step,
        "val_loss": val_loss,
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if extra:
        ckpt.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)  # troca atômica: um checkpoint nunca fica pela metade


@torch.no_grad()
def loss_floor(mix, vocals):
    """Menor perda possível para uma máscara em [0, 1] (com a melhor máscara).

    A perda não chega a zero porque M ⊙ |X| ≤ |X|: nos bins em que voz e
    acompanhamento se cancelam parcialmente, |V| > |X| e nenhuma máscara em
    [0, 1] alcança o alvo. A melhor máscara é M* = min(|V| / |X|, 1).
    """
    mag_x, _ = stft(mix)
    mag_v, _ = stft(vocals)
    x_norm, s = normalize(mag_x)
    v_norm = mag_v / s
    m_opt = torch.clamp(v_norm / (x_norm + 1e-12), 0, 1)
    return (m_opt * x_norm - v_norm).abs().mean().item()


def overfit_one(model, dataset, device, steps, lr):
    """Teste de sanidade: treina num único recorte.

    A perda deve cair até perto do piso calculado por loss_floor (não até zero,
    ver a docstring de loss_floor). Imprime a fração do intervalo
    (perda inicial - piso) já percorrida.
    """
    random.seed(0)
    # Escolhe, entre alguns recortes, o com mais energia de voz (evita um recorte silencioso).
    candidates = [dataset[0] for _ in range(20)]
    mix, vocals = max(candidates, key=lambda mv: mv[1].pow(2).sum().item())
    mix, vocals = mix.unsqueeze(0), vocals.unsqueeze(0)
    floor = loss_floor(mix, vocals)
    print(f"  piso da perda (máscara ótima em [0, 1]): {floor:.6f}")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    first = None
    for step in range(1, steps + 1):
        loss = batch_loss(model, mix, vocals, device)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
        if step % 50 == 0 or step == 1:
            closed = (first - loss.item()) / (first - floor)
            print(f"  passo {step:4d}  perda {loss.item():.6f}  "
                  f"({closed:.1%} do caminho entre a perda inicial e o piso)")
    return first, loss.item(), floor


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--no-skips", action="store_true", help="ablação: U-Net sem skip connections")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--out", default="checkpoints/")
    p.add_argument("--log-dir", default="results/")
    p.add_argument("--resume", action="store_true", help="continua de {out}/{variante}_last.pt")
    p.add_argument("--max-steps", type=int, default=None, help="sobrescreve train.max_steps")
    p.add_argument("--eval-every", type=int, default=None, help="sobrescreve train.eval_every")
    p.add_argument("--batch-size", type=int, default=None, help="sobrescreve train.batch_size")
    p.add_argument("--num-workers", type=int, default=None, help="sobrescreve train.num_workers")
    p.add_argument("--samples-per-epoch", type=int, default=2000)
    p.add_argument("--device", default=None, help="cuda ou cpu (padrão: cuda se disponível)")
    p.add_argument("--amp", action="store_true", help="mixed precision (só faz sentido em GPU)")
    p.add_argument("--overfit-one", type=int, default=0, metavar="PASSOS",
                   help="teste de sanidade: treina PASSOS passos num único recorte e sai")
    p.add_argument("--threads", type=int, default=None,
                   help="threads de CPU do PyTorch (útil para dividir a CPU entre dois treinos)")
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    cfg = load_config(args.config)
    tcfg = cfg["train"]
    max_steps = args.max_steps or tcfg["max_steps"]
    eval_every = args.eval_every or tcfg["eval_every"]
    batch_size = args.batch_size or tcfg["batch_size"]
    num_workers = tcfg["num_workers"] if args.num_workers is None else args.num_workers
    use_skips = not args.no_skips
    variant = "unet" if use_skips else "unet_noskip"
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(tcfg["seed"])

    model = build_unet(cfg["model"], use_skips=use_skips).to(device)
    print(f"Variante: {variant} | parâmetros: {count_parameters(model):,} | dispositivo: {device}")

    aug = tcfg["augment"]
    train_ds = SeparationDataset(tracks=load_split(args.data, "train"), train=True,
                                 samples_per_epoch=args.samples_per_epoch,
                                 gain_db=tuple(aug["random_gain_db"]) if aug["random_gain_db"] else None,
                                 swap_prob=aug["swap_accompaniment_prob"])

    if args.overfit_one:
        train_ds.gain_db = None
        print(f"Teste de sanidade: {args.overfit_one} passos num único recorte")
        first, last, floor = overfit_one(model, train_ds, device, args.overfit_one, tcfg["lr"])
        print(f"Perda: {first:.6f} -> {last:.6f} | piso {floor:.6f} | "
              f"{(first - last) / (first - floor):.1%} do caminho até o piso")
        return

    val_ds = SeparationDataset(tracks=load_split(args.data, "valid"), train=False)
    g = torch.Generator()
    g.manual_seed(tcfg["seed"])
    pin = device.type == "cuda"
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=False,
                                               num_workers=num_workers, generator=g,
                                               pin_memory=pin, drop_last=True,
                                               persistent_workers=num_workers > 0)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                             num_workers=0, pin_memory=pin)
    print(f"Treino: {len(train_ds.tracks)} músicas | validação: {len(val_ds.tracks)} músicas, "
          f"{len(val_ds)} recortes fixos")

    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp)

    out = Path(args.out)
    best_path, last_path = out / f"{variant}_best.pt", out / f"{variant}_last.pt"
    log_path = Path(args.log_dir) / f"train_log_{variant}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    step, best_val, bad_evals, elapsed_before = 0, float("inf"), 0, 0.0
    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        bad_evals, elapsed_before = ckpt["bad_evals"], ckpt.get("elapsed_s", 0.0)
        # Semente diferente por retomada, para não repetir a mesma sequência de recortes.
        set_seed(tcfg["seed"] + step)
        print(f"Retomando do passo {step} (melhor validação {best_val:.6f}, {bad_evals} sem melhora)")
    elif not log_path.exists() or not args.resume:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "train_loss", "val_loss", "elapsed_s"])

    model.train()
    t_start = time.time()
    running, n_running = 0.0, 0
    t_first = None
    stop = False
    while not stop:
        for mix, vocals in train_loader:
            loss = batch_loss(model, mix, vocals, device, amp=args.amp)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step += 1
            running += loss.item()
            n_running += 1

            # Estimativa de tempo por passo (descarta o 1º passo, que inclui aquecimento).
            if t_first is None:
                t_first = time.time()
            elif n_running == 50 and step <= eval_every:
                per_step = (time.time() - t_first) / 49
                print(f"Tempo por passo: {per_step:.3f} s -> {max_steps} passos ≈ "
                      f"{per_step * max_steps / 3600:.1f} h (sem contar a validação)")

            if step % eval_every == 0 or step >= max_steps:
                val = evaluate(model, val_loader, device)
                train_mean = running / n_running
                running, n_running = 0.0, 0
                elapsed = elapsed_before + time.time() - t_start
                improved = val < best_val
                if improved:
                    best_val, bad_evals = val, 0
                    save_checkpoint(best_path, model, cfg, use_skips, step, val)
                else:
                    bad_evals += 1
                save_checkpoint(last_path, model, cfg, use_skips, step, val, optimizer,
                                extra={"best_val": best_val, "bad_evals": bad_evals, "elapsed_s": elapsed})
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([step, f"{train_mean:.6f}", f"{val:.6f}", f"{elapsed:.0f}"])
                print(f"passo {step:6d} | treino {train_mean:.6f} | validação {val:.6f}"
                      f"{' *melhor*' if improved else ''} | {elapsed / 60:.1f} min")
                if bad_evals >= tcfg["patience"]:
                    print(f"Early stopping: {bad_evals} avaliações sem melhora.")
                    stop = True
                    break
            if step >= max_steps:
                stop = True
                break

    print(f"Fim. Melhor validação: {best_val:.6f}. Checkpoints em {out}/, log em {log_path}")


if __name__ == "__main__":
    main()
