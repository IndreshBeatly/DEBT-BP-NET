# train.py
import os
import json
import argparse
from typing import Dict

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.amp import GradScaler, autocast
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

from dataloader import build_loaders
from model import CufflessBPNet


# ------------------------- utils -------------------------

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def denorm(x, mu, sd):
    return x * sd + mu


def z_mae(a, b):
    return float(torch.mean(torch.abs(a - b)).item())


def entropy_from_logits(logits: torch.Tensor, tau: float) -> torch.Tensor:
    """Mean entropy of softmax(logits/tau) over the time axis."""
    p = torch.softmax(logits / tau, dim=-1)
    ent = -(p * (torch.log(p + 1e-12))).sum(dim=-1)  # [B]
    return ent.mean()


def physics_monotone_loss(invpat: torch.Tensor,
                          beat_bp: torch.Tensor,
                          mask: torch.Tensor,
                          eps: float = 0.02) -> torch.Tensor:
    """
    Enforce local monotonic trend: Δ(1/PAT) * ΔBP >= 0.
    invpat: [B,K]
    beat_bp: [B,K,2]  # per-beat SBP, DBP predictions
    mask: [B,K]       # 1 valid, 0 invalid
    """
    # consecutive differences
    d_inv = invpat[:, 1:] - invpat[:, :-1]                   # [B,K-1]
    d_sbp = beat_bp[:, 1:, 0] - beat_bp[:, :-1, 0]           # [B,K-1]

    pair_mask = (mask[:, 1:] * mask[:, :-1]) > 0.5           # [B,K-1]
    pair_mask = pair_mask & (torch.abs(d_inv) > eps)

    if pair_mask.sum() == 0:
        return torch.zeros((), device=invpat.device)

    prod = d_inv * d_sbp                                      # want >= 0
    viol = torch.relu(-prod)                                  # penalize negatives
    viol = viol[pair_mask]
    return viol.mean()


def evaluate_epoch(model, loader, device, ystats, loss_cfg) -> Dict[str, float]:
    model.eval()
    sbp_mu, sbp_sd = ystats["sbp"]
    dbp_mu, dbp_sd = ystats["dbp"]

    loss_main = nn.SmoothL1Loss(beta=5.0)
    tau = model.tokenizer.tau
    stats = {"loss": 0.0, "sbp_mae": 0.0, "dbp_mae": 0.0,
             "sbp_mmHg": 0.0, "dbp_mmHg": 0.0}
    n = 0

    with torch.no_grad():
        for X, (y_z, demo) in tqdm(loader, desc="Val", leave=False):
            X = X.to(device, non_blocking=True)
            y_z = y_z.to(device, non_blocking=True)
            demo = demo.to(device, non_blocking=True)

            sbp_z_pred, dbp_z_pred, aux = model(X, demo)

            # main loss in z-space
            loss_sbp = loss_main(sbp_z_pred, y_z[:, 0])
            loss_dbp = loss_main(dbp_z_pred, y_z[:, 1])
            loss = loss_cfg["w_sbp"] * loss_sbp + loss_cfg["w_dbp"] * loss_dbp

            # entropy penalty
            r_ent = entropy_from_logits(aux["r_logit"], tau)
            f_ent = entropy_from_logits(aux["f_logit"], tau)
            loss += loss_cfg["lambda_ent"] * (r_ent + f_ent)

            # physics penalty (optional at val, small)
            invpat = 1.0 / (aux["pat"] + 1e-3)
            phy = physics_monotone_loss(invpat, aux["beat_bp"], aux["mask"],
                                        eps=loss_cfg["phy_eps"])
            loss += loss_cfg["lambda_phy_val"] * phy

            # accumulate
            stats["loss"] += float(loss.item())
            stats["sbp_mae"] += z_mae(sbp_z_pred, y_z[:, 0])
            stats["dbp_mae"] += z_mae(dbp_z_pred, y_z[:, 1])

            # to mmHg for monitoring
            sbp_mm = torch.abs(denorm(sbp_z_pred, sbp_mu, sbp_sd) -
                               denorm(y_z[:, 0], sbp_mu, sbp_sd)).mean()
            dbp_mm = torch.abs(denorm(dbp_z_pred, dbp_mu, dbp_sd) -
                               denorm(y_z[:, 1], dbp_mu, dbp_sd)).mean()
            stats["sbp_mmHg"] += float(sbp_mm.item())
            stats["dbp_mmHg"] += float(dbp_mm.item())
            n += 1

    for k in stats:
        stats[k] /= max(1, n)
    return stats


# ------------------------- training loop -------------------------

def train():
    ap = argparse.ArgumentParser()
    # data
    ap.add_argument("--data_root", type=str,
                    default="/home/beatly-digital/Documents/indresh/FULL_DATA_MIMIC/")
    ap.add_argument("--train_txt", type=str, default="/home/beatly-digital/Documents/indresh/DEBT-BPNET/data/train.txt")
    ap.add_argument("--val_txt", type=str, default="/home/beatly-digital/Documents/indresh/DEBT-BPNET/data/val.txt")
    ap.add_argument("--test_txt", type=str, default="/home/beatly-digital/Documents/indresh/DEBT-BPNET/data/test.txt")
    ap.add_argument("--fs", type=float, default=125.0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--balanced_sampler", action="store_true")
    ap.add_argument("--snr_threshold", type=float, default=None,
                    help="Optional PPG SNR gate; e.g., 0.6. Leave None to disable.")
    ap.add_argument("--max_windows_per_subject", type=int, default=None)

    # model / heads
    ap.add_argument("--max_beats", type=int, default=12)
    ap.add_argument("--trf_layers", type=int, default=2)
    ap.add_argument("--trf_heads", type=int, default=8)

    # optimization
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=2)
    ap.add_argument("--max_grad_norm", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)

    # losses
    ap.add_argument("--sbp_weight", type=float, default=1.2)
    ap.add_argument("--dbp_weight", type=float, default=1.0)
    ap.add_argument("--lambda_ent", type=float, default=2e-3)
    ap.add_argument("--lambda_phy", type=float, default=0.05)
    ap.add_argument("--lambda_phy_val", type=float, default=0.02)
    ap.add_argument("--phy_eps", type=float, default=0.02)

    # misc
    ap.add_argument("--outdir", type=str, default="./runs_pt/cuffless_bp")
    ap.add_argument("--patience", type=int, default=6)

    args = ap.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensure_dir(args.outdir)
    print(f"[INFO] Device: {device}")

    # ---------------- data ----------------
    train_loader, val_loader, test_loader, ystats = build_loaders(
        data_root=args.data_root,
        train_ids_txt=args.train_txt,
        val_ids_txt=args.val_txt,
        test_ids_txt=args.test_txt,
        fs=args.fs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        add_derivatives=True,
        snr_threshold=args.snr_threshold,
        resample_on_low_snr=True,
        balanced_sampler=args.balanced_sampler,
        extreme_boost=0.75,
        max_windows_per_subject=args.max_windows_per_subject,
        seed=args.seed
    )

    # Save normalization
    with open(os.path.join(args.outdir, "label_norm_stats.json"), "w") as f:
        json.dump(ystats, f, indent=2)
    print(f"[INFO] Label normalization saved → {os.path.join(args.outdir, 'label_norm_stats.json')}")

    # ---------------- model ----------------
    model = CufflessBPNet(
        fs=args.fs,
        in_ch_ppg=4,         # [PPG_minmax, PPG_z, VPG_z, APG_z]
        in_ch_ecg=1,         # [ECG_z]
        d_token=128,
        max_beats=args.max_beats,
        trf_layers=args.trf_layers,
        trf_heads=args.trf_heads,
        p_drop_enc=0.10,
        p_drop_trf=0.35
    ).to(device)

    # ---------------- optim/sched ----------------
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(device="cuda", enabled=(device.type == "cuda"))

    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, args.warmup_epochs * steps_per_epoch)

    warmup = LinearLR(optimizer, start_factor=0.0, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps))
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    # ---------------- losses cfg ----------------
    loss_cfg = dict(
        w_sbp=args.sbp_weight,
        w_dbp=args.dbp_weight,
        lambda_ent=args.lambda_ent,
        lambda_phy=args.lambda_phy,
        lambda_phy_val=args.lambda_phy_val,
        phy_eps=args.phy_eps
    )
    loss_main = nn.SmoothL1Loss(beta=5.0)  # Huber

    # ---------------- training ----------------
    best_val = float("inf")
    wait = 0
    best_path = os.path.join(args.outdir, "best_model.pt")

    sbp_mu, sbp_sd = ystats["sbp"]
    dbp_mu, dbp_sd = ystats["dbp"]
    tau = model.tokenizer.tau

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = {"loss": 0.0, "sbp_mae": 0.0, "dbp_mae": 0.0,
                   "sbp_mmHg": 0.0, "dbp_mmHg": 0.0}
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Train {epoch}/{args.epochs}", leave=False)
        for X, (y_z, demo) in pbar:
            X = X.to(device, non_blocking=True)
            y_z = y_z.to(device, non_blocking=True)
            demo = demo.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                sbp_z_pred, dbp_z_pred, aux = model(X, demo)

                # main regression in z-space
                loss_sbp = loss_main(sbp_z_pred, y_z[:, 0])
                loss_dbp = loss_main(dbp_z_pred, y_z[:, 1])
                loss = loss_cfg["w_sbp"] * loss_sbp + loss_cfg["w_dbp"] * loss_dbp

                # entropy penalty (encourage sharp landmarks)
                r_ent = entropy_from_logits(aux["r_logit"], tau)
                f_ent = entropy_from_logits(aux["f_logit"], tau)
                loss = loss + loss_cfg["lambda_ent"] * (r_ent + f_ent)

                # physics monotone penalty (use per-beat predictions + PAT)
                invpat = 1.0 / (aux["pat"] + 1e-3)        # [B,K]
                phy = physics_monotone_loss(invpat, aux["beat_bp"], aux["mask"],
                                            eps=loss_cfg["phy_eps"])
                loss = loss + loss_cfg["lambda_phy"] * phy

            scaler.scale(loss).backward()
            # grad clip
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            # per-batch scheduler step AFTER optimizer.step()
            scheduler.step()
            global_step += 1

            # running stats
            with torch.no_grad():
                running["loss"] += float(loss.item())
                running["sbp_mae"] += z_mae(sbp_z_pred, y_z[:, 0])
                running["dbp_mae"] += z_mae(dbp_z_pred, y_z[:, 1])

                # mmHg for display
                sbp_mm = torch.abs(denorm(sbp_z_pred, sbp_mu, sbp_sd) -
                                   denorm(y_z[:, 0], sbp_mu, sbp_sd)).mean()
                dbp_mm = torch.abs(denorm(dbp_z_pred, dbp_mu, dbp_sd) -
                                   denorm(y_z[:, 1], dbp_mu, dbp_sd)).mean()
                running["sbp_mmHg"] += float(sbp_mm.item())
                running["dbp_mmHg"] += float(dbp_mm.item())
            n_batches += 1

        for k in running:
            running[k] /= max(1, n_batches)

        # eval
        val_stats = evaluate_epoch(model, val_loader, device, ystats, loss_cfg)

        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"  Train(z): loss={running['loss']:.4f} | sbp_mae={running['sbp_mae']:.4f} | dbp_mae={running['dbp_mae']:.4f}")
        print(f"  Train(mmHg): SBP≈{running['sbp_mmHg']:.2f} | DBP≈{running['dbp_mmHg']:.2f}")
        print(f"  Val(z):   loss={val_stats['loss']:.4f} | sbp_mae={val_stats['sbp_mae']:.4f} | dbp_mae={val_stats['dbp_mae']:.4f}")
        print(f"  Val(mmHg): SBP≈{val_stats['sbp_mmHg']:.2f} | DBP≈{val_stats['dbp_mmHg']:.2f}")

        # early stopping on val loss
        if val_stats["loss"] < best_val - 1e-6:
            best_val = val_stats["loss"]
            wait = 0
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch
            }, best_path)
            print(f"[INFO] Saved new best → {best_path}")
        else:
            wait += 1
            if wait >= args.patience:
                print("[INFO] Early stopping triggered.")
                break

    # ---------------- testing ----------------
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"[INFO] Loaded best model from epoch {ckpt.get('epoch','?')}.")

    model.eval()
    csv_path = os.path.join(args.outdir, "test_predictions_mmHg.csv")
    sbp_mu, sbp_sd = ystats["sbp"]
    dbp_mu, dbp_sd = ystats["dbp"]

    rows = []
    with torch.no_grad():
        for X, (y_z, demo) in tqdm(test_loader, desc="Test", leave=False):
            X = X.to(device, non_blocking=True)
            y_z = y_z.to(device, non_blocking=True)
            demo = demo.to(device, non_blocking=True)

            sbp_z_pred, dbp_z_pred, _ = model(X, demo)

            sbp_true = denorm(y_z[:, 0], sbp_mu, sbp_sd).cpu().numpy()
            dbp_true = denorm(y_z[:, 1], dbp_mu, dbp_sd).cpu().numpy()
            sbp_hat = denorm(sbp_z_pred, sbp_mu, sbp_sd).cpu().numpy()
            dbp_hat = denorm(dbp_z_pred, dbp_mu, dbp_sd).cpu().numpy()

            rows.append(np.stack([sbp_true, dbp_true, sbp_hat, dbp_hat], axis=1))

    arr = np.concatenate(rows, axis=0)
    np.savetxt(csv_path, arr, delimiter=",",
               header="sbp_true,dbp_true,sbp_pred,dbp_pred", comments="")
    sbp_mae_mmHg = float(np.mean(np.abs(arr[:, 0] - arr[:, 2])))
    dbp_mae_mmHg = float(np.mean(np.abs(arr[:, 1] - arr[:, 3])))
    print(f"[TEST] MAE SBP (mmHg): {sbp_mae_mmHg:.2f}")
    print(f"[TEST] MAE DBP (mmHg): {dbp_mae_mmHg:.2f}")
    print(f"[INFO] Wrote predictions CSV → {csv_path}")

    # summary
    summary = {
        "test_mae_sbp_mmHg": sbp_mae_mmHg,
        "test_mae_dbp_mmHg": dbp_mae_mmHg,
        "best_model_path": best_path,
        "norm_stats_path": os.path.join(args.outdir, "label_norm_stats.json"),
        "pred_csv_path": csv_path
    }
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("[INFO] Saved summary.json")


if __name__ == "__main__":
    train()
