#!/usr/bin/env python3
"""
@file train_binpack.py
@brief Colab-ready 3-phase Factorized MoE trainer streaming .binpack directly from C++.

Key features:
  - Direct C++ .binpack streaming with multi-source interleaved mixing (e.g., 85% test80
    + 15% sf-searchtree-n200k) and large reservoir shuffle buffer.
  - Bitpacked CPU->GPU transfer (~650 B/pos) with GPU bitboard unpacking.
  - Single-pass unified Phase 2 (frozen backbone run once, all 4 experts trained jointly
    with per-expert normalized soft weights).
  - Mixed WDL+score loss on test80 and score-only loss on sf-searchtree (ply >= 9000).
  - bf16 autocast, optional torch.compile, zero per-step CUDA syncs, EMA in Phase 4.
  - Crash-safe W&B Artifacts checkpointing & resume (keeps only 'latest' and 'best'
    aliases, deleting older versions via artifact.delete() to stay under the 5 GB cap).
  - Mid-epoch validation on a fixed held-out buffer split by test80 vs sf-searchtree.
"""

from __future__ import annotations

import argparse
import copy
import getpass
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.optim as optim

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from binpack_dataset import (
    BinpackBatchLoader,
    BinpackSource,
    build_fixed_val_set,
    featurize_fens,
)
from export import export_native_weights
from loss import compute_binpack_loss
from model import (
    ARCH_PRESETS,
    ChessNetFactorizedMoE,
    build_king_dist_lut,
    unpack_compact_batch_gpu,
)


# =============================================================================
#   AUTH & W&B ARTIFACT RETENTION (5 GB Free-Tier Safe)
# =============================================================================

def load_dotenv_file(paths: Sequence[Path]) -> None:
    """Minimal .env parser (avoids extra dependency and never uses Colab Secrets)."""
    for p in paths:
        if not p.is_file():
            continue
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def ensure_wandb_auth(use_wandb: bool, prompt_if_missing: bool = False) -> bool:
    if not use_wandb:
        return False
    if not WANDB_AVAILABLE:
        print("[WARN] wandb not installed; continuing without W&B logging/artifacts.")
        return False
    here = Path(__file__).resolve().parent
    load_dotenv_file([here / ".env", here.parent / ".env", Path.cwd() / ".env"])
    if not os.environ.get("WANDB_API_KEY") and prompt_if_missing:
        key = getpass.getpass("Enter WANDB_API_KEY (leave blank to disable W&B): ").strip()
        if key:
            os.environ["WANDB_API_KEY"] = key
    if not os.environ.get("WANDB_API_KEY"):
        print("[WARN] WANDB_API_KEY not set (add to .env or env var); disabling W&B.")
        return False
    wandb.login(key=os.environ["WANDB_API_KEY"], relogin=False)
    return True


def prune_old_wandb_artifacts(
    api: Any,
    artifact_collection_path: str,
    keep_aliases: Sequence[str] = ("latest", "best"),
) -> int:
    """
    Delete older artifact versions lacking any alias in keep_aliases so total
    W&B storage stays well under the 5 GB free-tier cap.
    """
    keep = set(keep_aliases)
    deleted = 0
    try:
        versions = list(api.artifacts("checkpoint", artifact_collection_path))
    except Exception as exc:
        print(f"[WARN] Could not list artifacts for pruning ({artifact_collection_path}): {exc}")
        return 0
    for art in versions:
        aliases = set(getattr(art, "aliases", None) or [])
        if aliases & keep:
            continue
        try:
            art.delete()
            deleted += 1
        except Exception as exc:
            print(f"[WARN] Failed to delete old artifact {getattr(art, 'name', '?')}: {exc}")
    return deleted


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def _capture_rng_states() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_states(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
#   EMA, VALIDATION, AND CHECKPOINTING
# =============================================================================

@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    src = _unwrap_model(model)
    for ep, p in zip(ema_model.parameters(), src.parameters()):
        ep.mul_(decay).add_(p.detach(), alpha=1.0 - decay)


def compute_sparsity_reg(
    act: torch.Tensor,
    weight: float,
    target_active: float,
    ramp_width: float = 0.10,
) -> torch.Tensor:
    """Target-floored L1 penalty on ReLU activations (pure-tensor, compile-safe)."""
    if weight <= 0.0:
        return act.new_zeros(())
    act_f = act.float()
    with torch.no_grad():
        active_frac = (act_f > 0.0).float().mean()
        gate = ((active_frac - target_active) / max(ramp_width, 1e-6)).clamp(0.0, 1.0)
    return (weight * gate) * act_f.mean()


def compute_expert_sparsity_reg(
    ex_bn: torch.Tensor,
    route_weights: torch.Tensor,
    weight: float,
    target_active: float,
    ramp_width: float = 0.10,
) -> torch.Tensor:
    """Per-expert routing-weighted, target-floored L1 penalty (pure-tensor, compile-safe).

    Each expert is regularized only on positions it is routed to, and independently
    ramps to zero once its own routed active fraction reaches target_active.
    """
    if weight <= 0.0:
        return ex_bn.new_zeros(())
    ex_f = ex_bn.float()  # [B, E, C, H, W]
    w = route_weights.float()  # [B, E]
    per_sample_mean = ex_f.mean(dim=(2, 3, 4))  # [B, E]
    wsum = w.sum(dim=0)  # [E]
    has_samples = (wsum > 1e-6).float()
    safe_wsum = wsum.clamp_min(1e-6)
    with torch.no_grad():
        per_sample_act = (ex_f > 0.0).float().mean(dim=(2, 3, 4))  # [B, E]
        active_frac = (per_sample_act * w).sum(dim=0) / safe_wsum  # [E]
        gate = ((active_frac - target_active) / max(ramp_width, 1e-6)).clamp(0.0, 1.0) * has_samples
    ex_mean = (per_sample_mean * w).sum(dim=0) / safe_wsum  # [E]
    active_experts = has_samples.sum().clamp_min(1.0)
    return (weight * gate * ex_mean).sum() / active_experts


@torch.no_grad()
def run_validation(
    model: torch.nn.Module,
    val_buf: Dict[str, torch.Tensor],
    king_dist_lut: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    use_top2: bool,
    amp_dtype: Optional[torch.dtype],
) -> Dict[str, float]:
    model_eval = _unwrap_model(model)
    was_training = model_eval.training
    model_eval.eval()

    N = val_buf["score_cp"].size(0)
    bs = min(args.batch_size, N)

    total_loss = 0.0
    total_kl = 0.0
    total_brier = 0.0
    total_mae = 0.0
    total_ex_act = 0.0
    total_mix_act = 0.0
    total_n = 0

    t80_loss = 0.0
    t80_brier = 0.0
    t80_n = 0
    so_loss = 0.0
    so_mae = 0.0
    so_n = 0

    for start in range(0, N, bs):
        end = min(start + bs, N)
        bb = val_buf["branch_bits"][start:end].to(device, non_blocking=True)
        bp = val_buf["bypass_bits"][start:end].to(device, non_blocking=True)
        ks = val_buf["king_sqs"][start:end].to(device, non_blocking=True)
        gv = val_buf["globals"][start:end].to(device, non_blocking=True)
        rw = val_buf["top2_weights" if use_top2 else "base_weights"][start:end].to(
            device, non_blocking=True
        )
        sc = val_buf["score_cp"][start:end].to(device, non_blocking=True)
        rs = val_buf["result"][start:end].to(device, non_blocking=True)
        so = val_buf["is_score_only"][start:end].to(device, non_blocking=True)

        planes_list, bypass, global_v = unpack_compact_batch_gpu(
            bb, bp, ks, gv, king_dist_lut, dtype=torch.float32
        )
        if amp_dtype is not None and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                pred, mix_act, ex_bn = model_eval(
                    planes_list, bypass, global_v, weights=rw, return_acts=True
                )
        else:
            pred, mix_act, ex_bn = model_eval(
                planes_list, bypass, global_v, weights=rw, return_acts=True
            )

        loss, metrics = compute_binpack_loss(
            pred,
            sc,
            rs,
            so,
            loss_type=args.loss,
            eval_scale=args.eval_scale,
            wdl_lambda=args.wdl_lambda,
            power=args.power,
            balance_weight=args.balance_weight,
            return_metrics=True,
        )
        cnt = end - start
        total_loss += float(loss.item()) * cnt
        total_kl += float(metrics["kl_div"].item()) * cnt
        total_brier += float(metrics["brier_mse"].item()) * cnt
        total_mae += float(metrics["score_mae"].item()) * cnt
        per_sample_ex_act = (ex_bn > 0).float().mean(dim=(2, 3, 4))  # [B, E]
        rw_f = rw.float()
        routed_ex_act = (per_sample_ex_act * rw_f).sum(dim=1) / rw_f.sum(dim=1).clamp_min(1e-6)
        total_ex_act += float(routed_ex_act.mean().item()) * cnt
        total_mix_act += float((mix_act > 0).float().mean().item()) * cnt
        total_n += cnt

        c_t80 = int(metrics["t80_count"].item())
        if c_t80 > 0:
            t80_loss += float(metrics["t80_loss_sum"].item())
            t80_brier += float(metrics["t80_brier_sum"].item())
            t80_n += c_t80

        c_so = int(metrics["so_count"].item())
        if c_so > 0:
            so_loss += float(metrics["so_loss_sum"].item())
            so_mae += float(metrics["so_mae_sum"].item())
            so_n += c_so

    if was_training:
        model_eval.train()

    out = {
        "val/loss": total_loss / max(1, total_n),
        "val/kl_div": total_kl / max(1, total_n),
        "val/brier_mse": total_brier / max(1, total_n),
        "val/score_mae": total_mae / max(1, total_n),
        "val/ex_active_frac": total_ex_act / max(1, total_n),
        "val/mixer_active_frac": total_mix_act / max(1, total_n),
    }
    if t80_n > 0:
        out["val/test80_loss"] = t80_loss / t80_n
        out["val/test80_brier"] = t80_brier / t80_n
    if so_n > 0:
        out["val/searchtree_loss"] = so_loss / so_n
        out["val/searchtree_score_mae"] = so_mae / so_n
    return out


SANITY_LADDER_FENS: List[str] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",                      # 0: startpos WTM
    "r2q1rk1/pp2bppp/2n1bn2/2p5/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 w - - 0 9",            # 1: +2P MG WTM
    "r2q1rk1/pp2bppp/2n1bn2/2p5/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 b - - 0 9",            # 2: -2P MG BTM
    "r2q1rk1/ppp2ppp/2n1b3/2bp4/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 w - - 0 9",            # 3: +N MG WTM
    "r2q1rk1/ppp2ppp/2n1b3/2bp4/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 b - - 0 9",            # 4: -N MG BTM
    "3q1rk1/ppp2ppp/2n1bn2/2bp4/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 w - - 0 9",            # 5: +R MG WTM
    "3q1rk1/ppp2ppp/2n1bn2/2bp4/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 b - - 0 9",            # 6: -R MG BTM
    "r4rk1/ppp2ppp/2n1bn2/2bp4/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 w - - 0 9",             # 7: +Q MG WTM
    "r4rk1/ppp2ppp/2n1bn2/2bp4/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 b - - 0 9",             # 8: -Q MG BTM
    "8/p6p/5kp1/8/6p1/5P1n/8/2K5 w - - 0 42",                                       # 9: -N3P EG WTM
]


@torch.no_grad()
def run_material_sanity_probe(
    model: torch.nn.Module,
    sanity_buf: Dict[str, torch.Tensor],
    king_dist_lut: torch.Tensor,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    cp_scale: float = 271.591057,
):
    model_eval = _unwrap_model(model)
    was_training = model_eval.training
    model_eval.eval()

    bb = sanity_buf["branch_bits"].to(device, non_blocking=True)
    bp = sanity_buf["bypass_bits"].to(device, non_blocking=True)
    ks = sanity_buf["king_sqs"].to(device, non_blocking=True)
    gv = sanity_buf["globals"].to(device, non_blocking=True)
    rw = sanity_buf["top2_weights"].to(device, non_blocking=True)

    planes_list, bypass, global_v = unpack_compact_batch_gpu(
        bb, bp, ks, gv, king_dist_lut, dtype=torch.float32
    )
    if amp_dtype is not None and device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            pred = model_eval(planes_list, bypass, global_v, weights=rw)
    else:
        pred = model_eval(planes_list, bypass, global_v, weights=rw)

    p = pred.float()
    s = (p[:, 0] + 0.5 * p[:, 1]).clamp(1e-6, 1.0 - 1e-6)
    cps = (cp_scale * torch.log(s / (1.0 - s))).round().long().cpu().tolist()

    if was_training:
        model_eval.train()

    start_cp, up_2p, down_2p, up_n, down_n, up_r, down_r, up_q, down_q, down_n3p = cps
    monotonic = 1.0 if (down_q < down_2p and down_2p > down_n and down_n > down_r and down_r >= down_q) else 0.0
    metrics = {
        "val/sanity_up_2p_cp": float(up_2p),
        "val/sanity_down_2p_cp": float(down_2p),
        "val/sanity_up_q_cp": float(up_q),
        "val/sanity_down_q_cp": float(down_q),
        "val/sanity_down_n3p_cp": float(down_n3p),
        "val/sanity_monotonic_loss": monotonic,
    }
    summary = (
        f"[Sanity] start={start_cp:+d} | +2P={up_2p:+d}/{down_2p:+d} | "
        f"+N={up_n:+d}/{down_n:+d} | +R={up_r:+d}/{down_r:+d} | "
        f"+Q={up_q:+d}/{down_q:+d} | -N3P_EG={down_n3p:+d}"
    )
    return metrics, summary


def save_checkpoint(
    ckpt_dir: Path,
    model: torch.nn.Module,
    ema_model: Optional[torch.nn.Module],
    optimizer: optim.Optimizer,
    scheduler: Any,
    phase: int,
    global_step: int,
    phase_step: int,
    positions_seen: int,
    phase_positions_seen: int,
    best_val_loss: float,
    loader_state: Optional[str],
    args: argparse.Namespace,
    is_best: bool,
    wandb_run: Any = None,
    wandb_api: Any = None,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw = _unwrap_model(model)
    payload = {
        "model": raw.state_dict(),
        "ema_model": ema_model.state_dict() if ema_model is not None else None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "phase": int(phase),
        "global_step": int(global_step),
        "phase_step": int(phase_step),
        "positions_seen": int(positions_seen),
        "phase_positions_seen": int(phase_positions_seen),
        "best_val_loss": float(best_val_loss),
        "arch_config": raw.arch_config(),
        "loader_state": loader_state,
        "rng_states": _capture_rng_states(),
        "args": vars(args),
    }
    tmp_path = ckpt_dir / "latest.pt.tmp"
    latest_path = ckpt_dir / "latest.pt"
    torch.save(payload, tmp_path)
    tmp_path.replace(latest_path)

    if is_best:
        best_path = ckpt_dir / "best.pt"
        tmp_best = ckpt_dir / "best.pt.tmp"
        torch.save(payload, tmp_best)
        tmp_best.replace(best_path)

    if wandb_run is not None:
        aliases = ["latest"]
        if is_best:
            aliases.append("best")
        art_name = f"{args.wandb_artifact_prefix}"
        art = wandb.Artifact(
            name=art_name,
            type="checkpoint",
            metadata={
                "phase": int(phase),
                "global_step": int(global_step),
                "positions_seen": int(positions_seen),
                "best_val_loss": float(best_val_loss),
            },
        )
        art.add_file(str(latest_path), name="latest.pt")
        logged = wandb_run.log_artifact(art, aliases=aliases)
        try:
            logged.wait()
        except Exception:
            pass
        if wandb_api is not None and wandb_run.entity and wandb_run.project:
            collection = f"{wandb_run.entity}/{wandb_run.project}/{art_name}"
            pruned = prune_old_wandb_artifacts(api=wandb_api, artifact_collection_path=collection)
            if pruned:
                print(f"[W&B] Pruned {pruned} old checkpoint artifact(s) from {collection}")
    return latest_path


def try_load_resume_checkpoint(
    ckpt_dir: Path,
    resume_mode: str,
    wandb_run: Any,
    args: argparse.Namespace,
) -> Optional[Dict[str, Any]]:
    if resume_mode == "never":
        return None
    local_latest = ckpt_dir / "latest.pt"
    if local_latest.is_file():
        print(f"[Resume] Loading local checkpoint: {local_latest}")
        return torch.load(local_latest, map_location="cpu", weights_only=False)
    if wandb_run is not None and resume_mode in ("auto", "wandb"):
        art_ref = f"{wandb_run.entity}/{wandb_run.project}/{args.wandb_artifact_prefix}:latest"
        try:
            art = wandb_run.use_artifact(art_ref, type="checkpoint")
            dl_dir = art.download()
            ckpt_file = Path(dl_dir) / "latest.pt"
            if ckpt_file.is_file():
                print(f"[Resume] Downloaded W&B artifact checkpoint: {art_ref}")
                return torch.load(ckpt_file, map_location="cpu", weights_only=False)
        except Exception as exc:
            print(f"[Resume] No W&B :latest artifact found ({art_ref}): {exc}")
    return None


# =============================================================================
#   OPTIMIZER / SCHEDULER
# =============================================================================

def build_optimizer_and_scheduler(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
):
    params = [p for p in _unwrap_model(model).parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.99))
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps - 1))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def set_backbone_grad(model: torch.nn.Module, requires_grad: bool) -> None:
    raw = _unwrap_model(model)
    mods = [raw.branches, raw.pointwise_mixer]
    if raw.stem_global is not None:
        mods.append(raw.stem_global)
    for mod in mods:
        for p in mod.parameters():
            p.requires_grad = requires_grad


# =============================================================================
#   MAIN 3-PHASE LOOP
# =============================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Direct .binpack 3-phase MoE trainer")
    ap.add_argument("--test80-files", nargs="+", required=True, help="Primary game .binpack files (blended WDL+result)")
    ap.add_argument("--game2-files", nargs="*", default=[], help="Secondary game .binpack files (blended WDL+result)")
    ap.add_argument("--searchtree-files", nargs="*", default=[], help="sf-searchtree .binpack files (score-only)")
    ap.add_argument("--randmove-files", nargs="*", default=[], help="t80-randmove .binpack files (score-only)")
    ap.add_argument("--test80-weight", type=float, default=0.50)
    ap.add_argument("--game2-weight", type=float, default=0.0)
    ap.add_argument("--searchtree-weight", type=float, default=0.15)
    ap.add_argument("--randmove-weight", type=float, default=0.05)
    ap.add_argument("--arch", type=str, default="legacy_h2_ghead", choices=sorted(ARCH_PRESETS.keys()))
    ap.add_argument("--phases", type=str, default="1,2,4", help="Comma-separated phases to run")
    ap.add_argument("--p1-positions", type=int, default=400_000_000)
    ap.add_argument("--p2-positions", type=int, default=200_000_000)
    ap.add_argument("--p4-positions", type=int, default=400_000_000)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--shuffle-buffer", type=int, default=2_000_000)
    ap.add_argument("--loader-threads", type=int, default=4)
    ap.add_argument("--min-ply", type=int, default=8)
    ap.add_argument("--max-abs-score", type=int, default=30000)
    ap.add_argument("--tactical-keep-prob", type=float, default=0.25, help="Fraction of non-quiet tactical positions to retain (0=quiet only, 1=keep all)")
    ap.add_argument("--random-skip-prob", type=float, default=0.5)
    ap.add_argument("--val-mod", type=int, default=500)
    ap.add_argument("--val-positions", type=int, default=200_000)
    ap.add_argument("--val-every-positions", type=int, default=50_000_000)
    ap.add_argument("--ckpt-every-positions", type=int, default=50_000_000)
    ap.add_argument("--ckpt-every-minutes", type=float, default=15.0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--loss", type=str, default="mse", choices=["ce", "power", "mse"])
    ap.add_argument("--power", type=float, default=2.5)
    ap.add_argument("--eval-scale", type=float, default=410.0)
    ap.add_argument("--wdl-lambda", type=float, default=0.90)
    ap.add_argument("--balance-weight", type=float, default=0.0, help="Smooth 4*s*(1-s) emphasis around balanced positions (0 disables)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--p2-lr-scale", type=float, default=0.8)
    ap.add_argument("--p4-lr-scale", type=float, default=0.3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ex-l1", type=float, default=5e-3, help="Target-floored L1 penalty on expert bottleneck ReLU activations")
    ap.add_argument("--ex-sparsity-target", type=float, default=0.18, help="Target active fraction for expert bottleneck ReLU")
    ap.add_argument("--mixer-l1", type=float, default=1e-3, help="Target-floored L1 penalty on mixer ReLU activations")
    ap.add_argument("--mixer-sparsity-target", type=float, default=0.35, help="Target active fraction for mixer ReLU")
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Training device (auto picks cuda > mps > cpu)")
    ap.add_argument("--bf16", action="store_true", help="Enable bf16 autocast (auto-enabled on CUDA)")
    ap.add_argument("--no-bf16", action="store_true", help="Disable bf16 autocast")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="training/runs/retrain")
    ap.add_argument("--resume", type=str, default="auto", choices=["auto", "wandb", "never"])
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", type=str, default="io-chess-retrain")
    ap.add_argument("--wandb-id", type=str, default="")
    ap.add_argument("--wandb-name", type=str, default="")
    ap.add_argument("--wandb-artifact-prefix", type=str, default="io-chess-ckpt")
    ap.add_argument("--prompt-wandb-key", action="store_true")
    ap.add_argument("--export-at-end", action="store_true", default=True)
    ap.add_argument("--no-export", action="store_true")
    return ap.parse_args()


def _build_sources(args: argparse.Namespace) -> List[BinpackSource]:
    sources = [
        BinpackSource(
            files=args.test80_files,
            weight=args.test80_weight,
            source_id=0,
            force_score_only=False,
        )
    ]
    if args.game2_files:
        sources.append(
            BinpackSource(
                files=args.game2_files,
                weight=args.game2_weight if args.game2_weight > 0.0 else 0.50,
                source_id=3,
                force_score_only=False,
            )
        )
    if args.searchtree_files:
        sources.append(
            BinpackSource(
                files=args.searchtree_files,
                weight=args.searchtree_weight,
                source_id=1,
                force_score_only=True,
            )
        )
    if args.randmove_files:
        sources.append(
            BinpackSource(
                files=args.randmove_files,
                weight=args.randmove_weight,
                source_id=2,
                force_score_only=True,
            )
        )
    return sources


def main() -> None:
    args = parse_args()
    _seed_all(args.seed)

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    use_bf16 = (
        not args.no_bf16
        and device.type == "cuda"
        and (args.bf16 or torch.cuda.is_bf16_supported())
    )
    amp_dtype = torch.bfloat16 if use_bf16 else None
    print(f"[Init] device={device} arch={args.arch} loss={args.loss} bf16={use_bf16} batch={args.batch_size}")

    wandb_run = None
    wandb_api = None
    if ensure_wandb_auth(args.wandb, prompt_if_missing=args.prompt_wandb_key):
        run_id = args.wandb_id or f"io-chess-{args.arch}"
        wandb_run = wandb.init(
            project=args.wandb_project,
            id=run_id,
            name=args.wandb_name or run_id,
            resume="allow",
            config=vars(args),
        )
        wandb_api = wandb.Api()

    model = ChessNetFactorizedMoE.from_preset(args.arch).to(device)
    ema_model: Optional[torch.nn.Module] = None
    king_dist_lut = build_king_dist_lut(device=device)

    phases = [int(x.strip()) for x in args.phases.split(",") if x.strip()]
    phase_budgets = {
        1: int(args.p1_positions),
        2: int(args.p2_positions),
        4: int(args.p4_positions),
    }

    resume_payload = try_load_resume_checkpoint(ckpt_dir, args.resume, wandb_run, args)
    start_phase_idx = 0
    global_step = 0
    positions_seen = 0
    best_val_loss = float("inf")
    resume_phase_step = 0
    resume_phase_pos = 0
    resume_loader_state: Optional[str] = None
    resume_opt_state = None
    resume_sched_state = None

    if resume_payload is not None:
        _unwrap_model(model).load_state_dict(resume_payload["model"])
        saved_phase = int(resume_payload.get("phase", phases[0]))
        global_step = int(resume_payload.get("global_step", 0))
        positions_seen = int(resume_payload.get("positions_seen", 0))
        best_val_loss = float(resume_payload.get("best_val_loss", float("inf")))
        resume_phase_step = int(resume_payload.get("phase_step", 0))
        resume_phase_pos = int(resume_payload.get("phase_positions_seen", 0))
        resume_loader_state = resume_payload.get("loader_state")
        resume_opt_state = resume_payload.get("optimizer")
        resume_sched_state = resume_payload.get("scheduler")
        if resume_payload.get("ema_model") is not None:
            ema_model = copy.deepcopy(_unwrap_model(model)).to(device)
            ema_model.load_state_dict(resume_payload["ema_model"])
            ema_model.eval()
        if saved_phase in phases:
            start_phase_idx = phases.index(saved_phase)
            if resume_phase_pos >= phase_budgets.get(saved_phase, 0):
                start_phase_idx += 1
                resume_phase_step = 0
                resume_phase_pos = 0
                resume_loader_state = None
                resume_opt_state = None
                resume_sched_state = None
        _restore_rng_states(resume_payload.get("rng_states"))
        print(
            f"[Resume] Restored phase={saved_phase} global_step={global_step} "
            f"positions_seen={positions_seen:,} best_val={best_val_loss:.6f}"
        )

    if args.compile and device.type == "cuda":
        model = torch.compile(model)

    sources = _build_sources(args)
    print(f"[Val] Loading held-out validation buffer ({args.val_positions:,} positions, val_mod={args.val_mod})...")
    val_buf = build_fixed_val_set(
        sources=sources,
        num_positions=args.val_positions,
        chunk_size=min(args.batch_size, 8192),
        num_threads=args.loader_threads,
        max_abs_score=args.max_abs_score,
        tactical_keep_prob=args.tactical_keep_prob,
        val_mod=args.val_mod,
        seed=args.seed + 9999,
    )
    print(f"[Val] Ready: {val_buf['score_cp'].size(0):,} positions")
    sanity_buf = featurize_fens(SANITY_LADDER_FENS)

    for pidx in range(start_phase_idx, len(phases)):
        phase = phases[pidx]
        target_pos = phase_budgets[phase]
        if target_pos <= 0:
            continue

        total_phase_steps = max(1, math.ceil(target_pos / args.batch_size))
        warmup_steps = int(total_phase_steps * args.warmup_frac)

        if phase == 2:
            set_backbone_grad(model, False)
            phase_lr = args.lr * args.p2_lr_scale
        elif phase == 4:
            set_backbone_grad(model, True)
            phase_lr = args.lr * args.p4_lr_scale
            if ema_model is None:
                ema_model = copy.deepcopy(_unwrap_model(model)).to(device)
                ema_model.eval()
            if not (pidx == start_phase_idx and resume_payload is not None):
                # Phase 4 validates with exact C++ top-2 routing; track its own best checkpoint.
                best_val_loss = float("inf")
        else:
            set_backbone_grad(model, True)
            phase_lr = args.lr

        optimizer, scheduler = build_optimizer_and_scheduler(
            model,
            lr=phase_lr,
            weight_decay=args.weight_decay,
            total_steps=total_phase_steps,
            warmup_steps=warmup_steps,
        )

        phase_step = 0
        phase_pos = 0
        loader = BinpackBatchLoader(
            sources=sources,
            batch_size=args.batch_size,
            shuffle_buffer_size=args.shuffle_buffer,
            num_threads=args.loader_threads,
            min_ply=args.min_ply,
            max_abs_score=args.max_abs_score,
            tactical_keep_prob=args.tactical_keep_prob,
            random_skip_prob=args.random_skip_prob,
            val_mod=args.val_mod,
            is_val_split=False,
            seed=args.seed + phase * 1000,
            loop=True,
            pin_memory=(device.type == "cuda"),
            prefetch=2,
        )

        if pidx == start_phase_idx and resume_payload is not None:
            phase_step = resume_phase_step
            phase_pos = resume_phase_pos
            if resume_opt_state is not None:
                optimizer.load_state_dict(resume_opt_state)
            if resume_sched_state is not None:
                scheduler.load_state_dict(resume_sched_state)
            if resume_loader_state:
                loader.set_state(resume_loader_state)
            resume_payload = None

        print(
            f"\n=== Phase {phase} | target={target_pos:,} pos | steps={total_phase_steps:,} "
            f"| lr={phase_lr:.2e} | resume_pos={phase_pos:,} ==="
        )
        model.train()
        running_loss = torch.zeros((), device=device)
        running_reg = torch.zeros((), device=device)
        running_steps = 0
        last_val_pos = phase_pos
        last_ckpt_pos = phase_pos
        last_ckpt_time = time.monotonic()
        t_start = time.monotonic()
        pos_since_start = 0

        try:
            while phase_pos < target_pos:
                batch = loader.next_batch()
                if batch is None:
                    break
                bsz = int(batch["score_cp"].size(0))
                bb = batch["branch_bits"].to(device, non_blocking=True)
                bp = batch["bypass_bits"].to(device, non_blocking=True)
                ks = batch["king_sqs"].to(device, non_blocking=True)
                gv = batch["globals"].to(device, non_blocking=True)
                bw = batch["base_weights"].to(device, non_blocking=True)
                tw = batch["top2_weights"].to(device, non_blocking=True)
                sc = batch["score_cp"].to(device, non_blocking=True)
                rs = batch["result"].to(device, non_blocking=True)
                so = batch["is_score_only"].to(device, non_blocking=True)

                planes_list, bypass, global_v = unpack_compact_batch_gpu(
                    bb, bp, ks, gv, king_dist_lut, dtype=torch.float32
                )

                optimizer.zero_grad(set_to_none=True)
                raw = _unwrap_model(model)

                if phase == 2:
                    # Single-pass unified Phase 2: frozen backbone once, all 4 experts trained
                    # with per-expert normalized soft weights so rare experts get full signal.
                    with torch.no_grad():
                        if amp_dtype is not None:
                            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                                feats = raw.forward_backbone(planes_list, bypass, global_v)
                        else:
                            feats = raw.forward_backbone(planes_list, bypass, global_v)
                    if args.ex_l1 > 0.0:
                        if amp_dtype is not None:
                            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                                ex_wdl, ex_bn = raw.forward_experts_from_features(
                                    feats, global_v=global_v, return_logits=False, return_bottlenecks=True
                                )
                        else:
                            ex_wdl, ex_bn = raw.forward_experts_from_features(
                                feats, global_v=global_v, return_logits=False, return_bottlenecks=True
                            )
                    else:
                        if amp_dtype is not None:
                            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                                ex_wdl = raw.forward_experts_from_features(
                                    feats, global_v=global_v, return_logits=False
                                )
                        else:
                            ex_wdl = raw.forward_experts_from_features(
                                feats, global_v=global_v, return_logits=False
                            )
                        ex_bn = None

                    ex_losses = []
                    for e in range(raw.n_experts):
                        le, _ = compute_binpack_loss(
                            ex_wdl[:, e, :],
                            sc,
                            rs,
                            so,
                            loss_type=args.loss,
                            eval_scale=args.eval_scale,
                            wdl_lambda=args.wdl_lambda,
                            power=args.power,
                            balance_weight=args.balance_weight,
                            sample_weights=bw[:, e],
                            return_metrics=False,
                        )
                        ex_losses.append(le)
                    task_loss = torch.stack(ex_losses).mean()
                    reg_loss = (
                        compute_expert_sparsity_reg(ex_bn, bw, args.ex_l1, args.ex_sparsity_target)
                        if ex_bn is not None
                        else task_loss.new_zeros(())
                    )
                    loss = task_loss + reg_loss
                else:
                    rw = tw if phase == 4 else bw
                    use_reg = (args.ex_l1 > 0.0 or args.mixer_l1 > 0.0)
                    if use_reg:
                        if amp_dtype is not None:
                            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                                pred, mix_act, ex_bn = model(
                                    planes_list, bypass, global_v, weights=rw, return_acts=True
                                )
                        else:
                            pred, mix_act, ex_bn = model(
                                planes_list, bypass, global_v, weights=rw, return_acts=True
                            )
                    else:
                        if amp_dtype is not None:
                            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                                pred = model(planes_list, bypass, global_v, weights=rw)
                        else:
                            pred = model(planes_list, bypass, global_v, weights=rw)
                        mix_act = None
                        ex_bn = None
                    task_loss, _ = compute_binpack_loss(
                        pred,
                        sc,
                        rs,
                        so,
                        loss_type=args.loss,
                        eval_scale=args.eval_scale,
                        wdl_lambda=args.wdl_lambda,
                        power=args.power,
                        balance_weight=args.balance_weight,
                        return_metrics=False,
                    )
                    if use_reg:
                        reg_loss = (
                            compute_expert_sparsity_reg(ex_bn, rw, args.ex_l1, args.ex_sparsity_target)
                            + compute_sparsity_reg(mix_act, args.mixer_l1, args.mixer_sparsity_target)
                        )
                    else:
                        reg_loss = task_loss.new_zeros(())
                    loss = task_loss + reg_loss

                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(raw.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()

                if phase == 4 and ema_model is not None:
                    update_ema(ema_model, model, args.ema_decay)

                # Accumulate on GPU — zero per-step CUDA sync!
                running_loss += task_loss.detach()
                running_reg += reg_loss.detach()
                running_steps += 1
                global_step += 1
                phase_step += 1
                phase_pos += bsz
                positions_seen += bsz
                pos_since_start += bsz

                if running_steps >= args.log_every:
                    avg_l = float((running_loss / running_steps).item())
                    avg_reg = float((running_reg / running_steps).item())
                    elapsed = max(1e-6, time.monotonic() - t_start)
                    pos_s = pos_since_start / elapsed
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"[P{phase}] step={phase_step}/{total_phase_steps} "
                        f"pos={phase_pos:,}/{target_pos:,} loss={avg_l:.5f} reg={avg_reg:.5f} "
                        f"lr={cur_lr:.2e} speed={pos_s:,.0f} pos/s"
                    )
                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "phase": phase,
                                "train/loss": avg_l,
                                "train/reg_loss": avg_reg,
                                "train/lr": cur_lr,
                                "train/pos_per_sec": pos_s,
                                "positions_seen": positions_seen,
                            },
                            step=global_step,
                        )
                    running_loss.zero_()
                    running_reg.zero_()
                    running_steps = 0

                need_val = (phase_pos - last_val_pos) >= args.val_every_positions
                need_ckpt = (
                    (phase_pos - last_ckpt_pos) >= args.ckpt_every_positions
                    or (time.monotonic() - last_ckpt_time) >= (args.ckpt_every_minutes * 60.0)
                )

                if need_val:
                    eval_net = ema_model if (phase == 4 and ema_model is not None) else model
                    val_metrics = run_validation(
                        eval_net, val_buf, king_dist_lut, device, args,
                        use_top2=(phase == 4), amp_dtype=amp_dtype,
                    )
                    sanity_metrics, sanity_str = run_material_sanity_probe(
                        eval_net, sanity_buf, king_dist_lut, device,
                        amp_dtype=amp_dtype,
                    )
                    vloss = val_metrics["val/loss"]
                    is_best = vloss < best_val_loss
                    if is_best:
                        best_val_loss = vloss
                    print(
                        f"[Val P{phase}] loss={vloss:.5f} kl={val_metrics['val/kl_div']:.5f} "
                        f"brier={val_metrics['val/brier_mse']:.5f} mae={val_metrics['val/score_mae']:.5f} "
                        f"ex_act={val_metrics['val/ex_active_frac']*100:.1f}% "
                        f"mix_act={val_metrics['val/mixer_active_frac']*100:.1f}% "
                        f"{'*BEST*' if is_best else ''}"
                    )
                    print(sanity_str)
                    if wandb_run is not None:
                        wandb_run.log(
                            {**val_metrics, **sanity_metrics, "phase": phase, "positions_seen": positions_seen},
                            step=global_step,
                        )
                    last_val_pos = phase_pos
                    if is_best or need_ckpt:
                        save_checkpoint(
                            ckpt_dir, model, ema_model, optimizer, scheduler,
                            phase, global_step, phase_step, positions_seen, phase_pos,
                            best_val_loss, loader.get_state(), args, is_best,
                            wandb_run=wandb_run, wandb_api=wandb_api,
                        )
                        last_ckpt_pos = phase_pos
                        last_ckpt_time = time.monotonic()
                elif need_ckpt:
                    save_checkpoint(
                        ckpt_dir, model, ema_model, optimizer, scheduler,
                        phase, global_step, phase_step, positions_seen, phase_pos,
                        best_val_loss, loader.get_state(), args, False,
                        wandb_run=wandb_run, wandb_api=wandb_api,
                    )
                    last_ckpt_pos = phase_pos
                    last_ckpt_time = time.monotonic()

            # End-of-phase validation + checkpoint (skip duplicate val if we just validated)
            if phase_pos != last_val_pos:
                eval_net = ema_model if (phase == 4 and ema_model is not None) else model
                val_metrics = run_validation(
                    eval_net, val_buf, king_dist_lut, device, args,
                    use_top2=(phase == 4), amp_dtype=amp_dtype,
                )
                sanity_metrics, sanity_str = run_material_sanity_probe(
                    eval_net, sanity_buf, king_dist_lut, device,
                    amp_dtype=amp_dtype,
                )
                vloss = val_metrics["val/loss"]
                is_best = vloss < best_val_loss
                if is_best:
                    best_val_loss = vloss
                print(
                    f"[End P{phase}] val_loss={vloss:.5f} kl={val_metrics['val/kl_div']:.5f} "
                    f"brier={val_metrics['val/brier_mse']:.5f} mae={val_metrics['val/score_mae']:.5f} "
                    f"ex_act={val_metrics['val/ex_active_frac']*100:.1f}% "
                    f"mix_act={val_metrics['val/mixer_active_frac']*100:.1f}% "
                    f"{'*BEST*' if is_best else ''}"
                )
                print(sanity_str)
                if wandb_run is not None:
                    wandb_run.log(
                        {**val_metrics, **sanity_metrics, "phase": phase, "positions_seen": positions_seen},
                        step=global_step,
                    )
                save_checkpoint(
                    ckpt_dir, model, ema_model, optimizer, scheduler,
                    phase, global_step, phase_step, positions_seen, phase_pos,
                    best_val_loss, loader.get_state(), args, is_best,
                    wandb_run=wandb_run, wandb_api=wandb_api,
                )
            elif phase_pos != last_ckpt_pos:
                save_checkpoint(
                    ckpt_dir, model, ema_model, optimizer, scheduler,
                    phase, global_step, phase_step, positions_seen, phase_pos,
                    best_val_loss, loader.get_state(), args, False,
                    wandb_run=wandb_run, wandb_api=wandb_api,
                )
        finally:
            loader.close()

    if args.export_at_end and not args.no_export:
        export_dir = out_dir / "exported"
        export_dir.mkdir(parents=True, exist_ok=True)
        weights_out = export_dir / "native_weights.bin"
        best_ckpt_path = ckpt_dir / "best.pt"
        if best_ckpt_path.is_file():
            best_payload = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            export_net = ChessNetFactorizedMoE(**best_payload["arch_config"]).cpu().eval()
            best_sd = best_payload.get("ema_model") or best_payload["model"]
            export_net.load_state_dict(best_sd)
            src_label = f"best.pt (phase={best_payload.get('phase')}, val_loss={best_payload.get('best_val_loss'):.5f})"
        else:
            export_net = (ema_model if ema_model is not None else _unwrap_model(model)).cpu().eval()
            src_label = "final in-memory model"
        export_native_weights(weights_out, export_net)
        arch_json = export_dir / "arch_config.json"
        arch_json.write_text(json.dumps(export_net.arch_config(), indent=2), encoding="utf-8")
        print(f"[Export] Wrote {weights_out} from {src_label}")
        if wandb_run is not None:
            model_art = wandb.Artifact(
                name=f"{args.wandb_artifact_prefix}-exported",
                type="model",
                metadata={"best_val_loss": float(best_val_loss), "arch": args.arch},
            )
            model_art.add_file(str(weights_out), name="native_weights.bin")
            model_art.add_file(str(arch_json), name="arch_config.json")
            wandb_run.log_artifact(model_art, aliases=["latest", "best"])

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
