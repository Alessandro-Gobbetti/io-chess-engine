"""
@file loss.py
@brief Loss functions for training the chess neural network.

Provides functions to compute custom loss metrics combining Win-Draw-Loss (WDL)
probabilities and regularization penalties.
"""

# Loss functions for Residual MoE training.
#
# Three loss types:
#   - BASE: Standard WDL loss for base experts
#   - KILLER: Zoomed WDL (focus on winning positions)
#   - SURVIVOR: Zoomed WDL (focus on defensive positions)

from typing import Optional
import torch
from typing import Optional
import torch.nn.functional as F


def base_loss_components(
    pred_wdl,
    target_wdl,
    wdl_weight=1.0,
):
    """
    Standard loss for base experts (Tactical, Strategic, Major End, Minor End).
    
    WDL is the primary objective using Brier-style MSE.
    
    Args:
        pred_wdl: [B, 3] predicted WDL probabilities (from softmax)
        target_wdl: [B, 3] target WDL probabilities
        
    Returns:
        (total_loss, weighted_wdl_loss)
    """
    # Brier-style MSE on soft WDL targets.
    loss_wdl = F.mse_loss(pred_wdl, target_wdl, reduction='mean')
    
    weighted_wdl = wdl_weight * loss_wdl
    return weighted_wdl, weighted_wdl


def base_loss(pred_wdl, target_wdl, wdl_weight=1.0):
    total, _ = base_loss_components(
        pred_wdl,
        target_wdl,
        wdl_weight=wdl_weight,
    )
    return total


def killer_loss(pred_wdl, target_wdl, wdl_weight=1.0):
    """
    Zoomed loss for Killer expert (winning positions).
    
    KILLER sees positions where STM is winning (eval > 150cp).
    Since they will be combined with base experts via residual addition,
    the killer expert learns to predict a CORRECTION that emphasizes win certainty.
    
    Zoomed WDL: Maps WinProb [0.60, 1.0] -> [0.0, 1.0]
    This creates stronger gradients in winning positions where base experts plateau.
    
    The output should be interpreted as:
    - High zoomed_win = "base expert underestimates win probability, add more"
    - Low zoomed_win = "base expert is already confident enough"
    """
    # Extract win probability and zoom from [0.60, 1.0] -> [0.0, 1.0]
    # Lower threshold (0.60) since killer activates at +150cp which is ~60% win rate
    raw_win = target_wdl[:, 0]
    zoomed_win = torch.clamp((raw_win - 0.60) / 0.40, 0.0, 1.0)
    
    # Residual target: how much more confident should we be?
    # If raw_win=0.80 -> zoomed_win=0.50 (medium correction)
    # If raw_win=1.00 -> zoomed_win=1.00 (full confidence)
    new_target = torch.stack([
        zoomed_win,
        1.0 - zoomed_win,  # Remainder interpreted as "no additional correction needed"
        torch.zeros_like(zoomed_win)  # Never predict loss in killer positions
    ], dim=1)
    
    # Cross-entropy loss (more stable than KL div)
    log_pred = torch.log(pred_wdl + 1e-8)
    loss_wdl = -torch.sum(new_target * log_pred, dim=1).mean()
    
    return wdl_weight * loss_wdl


def survivor_loss(pred_wdl, target_wdl, wdl_weight=1.0):
    """
    Zoomed loss for Survivor expert (losing positions).
    
    SURVIVOR sees positions where STM is losing (eval < -150cp).
    The goal is to find defensive resources - draws or prolonging the game.
    
    Zoomed WDL: Maps LossProb [0.60, 1.0] -> [0.0, 1.0]
    Focus: Maximize draw probability, not just predict loss correctly.
    
    The output emphasizes:
    - Draw probability as the primary "hope" signal
    - Lower zoomed_loss = more swindle potential
    """
    raw_loss = target_wdl[:, 2]
    raw_draw = target_wdl[:, 1]
    
    # Zoom loss from [0.60, 1.0] -> [0.0, 1.0]
    zoomed_loss = torch.clamp((raw_loss - 0.60) / 0.40, 0.0, 1.0)
    
    # Emphasis on draw - survivor's goal is finding draws, not accepting loss
    # Scale up draw probability to reward finding defensive resources
    draw_emphasis = torch.clamp(raw_draw * 2.0, 0.0, 0.5)  # Cap at 0.5
    
    new_target = torch.stack([
        torch.zeros_like(zoomed_loss),  # No win expected
        draw_emphasis + (1.0 - zoomed_loss) * 0.5,  # Draw = hope
        zoomed_loss * (1.0 - draw_emphasis)  # Adjusted loss
    ], dim=1)
    
    # Normalize to ensure it sums to 1
    new_target = new_target / (new_target.sum(dim=1, keepdim=True) + 1e-8)
    
    # Cross-entropy loss (more stable than KL div)
    log_pred = torch.log(pred_wdl + 1e-8)
    loss_wdl = -torch.sum(new_target * log_pred, dim=1).mean()
    
    return wdl_weight * loss_wdl


def gater_loss(pred_gates, target_gates):
    """
    Distillation loss for SmartGater.
    
    Args:
        pred_gates: [B, 2] predicted [survivor, killer] gates
        target_gates: [B, 2] teacher [survivor, killer] gates from C++
        
    Returns:
        Scalar MSE loss
    """
    return F.mse_loss(pred_gates, target_gates)


def moe_loss(pred_wdl, target_wdl, expert_type='BASE'):
    """
    Unified loss function with expert type selection.
    
    Args:
        pred_wdl: [B, 3]
        target_wdl: [B, 3]
        expert_type: 'BASE', 'KILLER', or 'SURVIVOR'
    """
    if expert_type == 'BASE':
        return base_loss(pred_wdl, target_wdl)
    elif expert_type == 'KILLER':
        return killer_loss(pred_wdl, target_wdl)
    elif expert_type == 'SURVIVOR':
        return survivor_loss(pred_wdl, target_wdl)
    else:
        raise ValueError(f"Unknown expert_type: {expert_type}")


# =============================================================================
#   BINPACK WDL TARGETS & MULTI-SOURCE LOSS (test80 + sf-searchtree)
# =============================================================================

def build_wdl_targets(
    score_cp: torch.Tensor,
    result: torch.Tensor,
    eval_scale: float = 400.0,
    wdl_lambda: float = 0.75,
):
    """
    Build blended (score + game result) WDL targets in float32.

    Matches engine WDLConverter exact inverse for the eval component:
      s_eval = sigmoid(score_cp / eval_scale)
      q_eval = [s_eval^2, 2*s_eval*(1 - s_eval), (1 - s_eval)^2]
      q_res  = one_hot(result) where result in {-1, 0, +1}
      q_tgt  = wdl_lambda * q_eval + (1 - wdl_lambda) * q_res
    """
    s_eval = torch.sigmoid(score_cp.float() / float(eval_scale))
    one_m = 1.0 - s_eval
    q_eval = torch.stack([s_eval * s_eval, 2.0 * s_eval * one_m, one_m * one_m], dim=-1)

    res_i = result.long()
    q_res = torch.stack(
        [
            (res_i > 0).float(),
            (res_i == 0).float(),
            (res_i < 0).float(),
        ],
        dim=-1,
    )
    lam = float(wdl_lambda)
    q_target = lam * q_eval + (1.0 - lam) * q_res
    return q_target, s_eval


def compute_binpack_loss(
    pred_wdl: torch.Tensor,
    score_cp: torch.Tensor,
    result: torch.Tensor,
    is_score_only: torch.Tensor,
    loss_type: str = "power",
    eval_scale: float = 410.0,
    wdl_lambda: float = 0.85,
    power: float = 2.5,
    balance_weight: float = 0.5,
    sample_weights: Optional[torch.Tensor] = None,
    return_metrics: bool = False,
):
    """
    Compute loss across mixed test80 (WDL+score) and sf-searchtree (score-only) batches.

    Default 'power' loss is tuned for blunder avoidance + balanced-position precision:
      - |s_pred - s_tgt|^2.5 penalizes large eval blunders sharply while compressing
        +2000 cp vs +1000 cp naturally (s = 0.992 vs 0.920).
      - +0.25 * MSE keeps sharp gradients on small +-50..100 cp errors and calibrates
        the 3-class W/D/L head (D probability) without log-loss blow-ups.
      - Smooth balanced-position weight 1 + balance_weight * 4*s*(1-s) emphasizes
        balanced positions (1.5x at 0 cp, tapering to 1.01x at +2000 cp).

    For is_score_only == 1 (ply >= 9000), ONLY expected score s_pred = W + 0.5*D is
    trained against s_eval = sigmoid(score_cp / eval_scale); game result is ignored
    so fake result=0 labels never corrupt the Draw head.
    """
    eps = 1e-7
    p = torch.clamp(pred_wdl.float(), min=eps, max=1.0 - eps)
    s_pred = torch.clamp(p[:, 0] + 0.5 * p[:, 1], min=eps, max=1.0 - eps)

    q_target, s_eval = build_wdl_targets(
        score_cp, result, eval_scale=eval_scale, wdl_lambda=wdl_lambda
    )
    q_target_c = torch.clamp(q_target, min=eps, max=1.0)
    s_target = torch.clamp(q_target[:, 0] + 0.5 * q_target[:, 1], min=eps, max=1.0 - eps)
    s_eval_c = torch.clamp(s_eval, min=eps, max=1.0 - eps)

    so_mask = is_score_only.bool()
    t80_mask = ~so_mask

    if loss_type == "ce":
        per_t80 = -(q_target * torch.log(p)).sum(dim=-1)
        per_so = -(s_eval * torch.log(s_pred) + (1.0 - s_eval) * torch.log(1.0 - s_pred))
    elif loss_type == "power":
        pw = float(power)
        per_t80 = (s_pred - s_target).abs().pow(pw) + 0.25 * ((p - q_target) ** 2).mean(dim=-1)
        per_so = (s_pred - s_eval).abs().pow(pw) + 0.25 * ((s_pred - s_eval) ** 2)
    elif loss_type == "mse":
        per_t80 = ((p - q_target) ** 2).mean(dim=-1)
        per_so = (s_pred - s_eval) ** 2
    else:
        raise ValueError(f"Unsupported loss_type '{loss_type}' (choose ce, power, mse)")

    per_sample = torch.where(so_mask, per_so, per_t80)
    s_ref = torch.where(so_mask, s_eval, s_target)

    bw_coeff = float(balance_weight)
    if bw_coeff > 0.0:
        bal_w = 1.0 + bw_coeff * (4.0 * s_ref * (1.0 - s_ref))
    else:
        bal_w = None

    if sample_weights is not None and bal_w is not None:
        w = sample_weights.float() * bal_w
        loss = (per_sample * w).sum() / w.sum().clamp_min(1e-8)
    elif sample_weights is not None:
        w = sample_weights.float()
        loss = (per_sample * w).sum() / w.sum().clamp_min(1e-8)
    elif bal_w is not None:
        loss = (per_sample * bal_w).sum() / bal_w.sum().clamp_min(1e-8)
    else:
        loss = per_sample.mean()

    if not return_metrics:
        return loss, None

    with torch.no_grad():
        kl_t80 = (q_target_c * (torch.log(q_target_c) - torch.log(p))).sum(dim=-1)
        kl_so = s_eval_c * (torch.log(s_eval_c) - torch.log(s_pred)) + (1.0 - s_eval_c) * (
            torch.log(1.0 - s_eval_c) - torch.log(1.0 - s_pred)
        )
        kl_all = torch.where(so_mask, kl_so, kl_t80)

        brier_t80 = ((p - q_target) ** 2).mean(dim=-1)
        brier_so = (s_pred - s_eval) ** 2
        brier_all = torch.where(so_mask, brier_so, brier_t80)

        s_ref = torch.where(so_mask, s_eval, s_target)
        score_mae = (s_pred - s_ref).abs()

        metrics = {
            "kl_div": kl_all.mean(),
            "brier_mse": brier_all.mean(),
            "score_mae": score_mae.mean(),
            "t80_count": t80_mask.sum().float(),
            "so_count": so_mask.sum().float(),
            "t80_loss_sum": per_sample[t80_mask].sum() if t80_mask.any() else torch.zeros((), device=p.device),
            "t80_brier_sum": brier_t80[t80_mask].sum() if t80_mask.any() else torch.zeros((), device=p.device),
            "so_loss_sum": per_sample[so_mask].sum() if so_mask.any() else torch.zeros((), device=p.device),
            "so_mae_sum": score_mae[so_mask].sum() if so_mask.any() else torch.zeros((), device=p.device),
        }
    return loss, metrics


# =============================================================================
#   SANITY CHECK
# =============================================================================
if __name__ == "__main__":
    print("--- Loss Function Check ---")
    
    B = 8
    pred_wdl = F.softmax(torch.randn(B, 3), dim=1)
    target_wdl = F.softmax(torch.randn(B, 3), dim=1)
    
    # Test each loss type
    for expert_type in ['BASE', 'KILLER', 'SURVIVOR']:
        loss = moe_loss(pred_wdl, target_wdl, expert_type)
        print(f"{expert_type:10} loss: {loss.item():.4f}")
    
    # Test gater loss
    pred_gates = torch.sigmoid(torch.randn(B, 2))
    target_gates = torch.rand(B, 2)
    g_loss = gater_loss(pred_gates, target_gates)
    print(f"{'GATER':10} loss: {g_loss.item():.4f}")
    
    print("Status: OK ✓")
