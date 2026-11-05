"""
@file model.py
@brief Lightweight MoE Model for Chess Evaluation (Factorized Cache Architecture).

RULES FOR C++ PERFORMANCE:
1. NO 3x3 CONVOLUTIONS AFTER THE MIXER. (Preserves spatial caching).
2. Dense layers must be protected by a 1x1 bottleneck to minimize Flat size.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class PieceBranch(nn.Module):
    """
    The deep, cacheable spatial logic for a single piece type.
    Because these are computed BEFORE the mixer, they only cost CPU cycles
    when the specific piece type moves.
    """
    def __init__(self, in_channels, mid_channels=16):
        super().__init__()
        # Layer 0: 3x3 Conv
        self.conv0 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1)
        
        # Layer 1: depthwise 3x3 Conv (groups=channels)
        self.conv1 = nn.Conv2d(
            mid_channels,
            mid_channels,
            kernel_size=3,
            padding=1,
            groups=mid_channels,
        )
        
        # Layer 2: pointwise 1x1 Conv
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=1)
        
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.act(self.conv0(x))
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        return x


class LightExpert(nn.Module):
    """
    The ultra-fast Dense Expert. 
    It compresses the massive Mixer output down to a small bottleneck before flattening.
    """
    def __init__(
        self,
        mixer_channels=64,
        bottleneck_channels=32,
        hidden_dim=128,
        expert_pool="flat",
    ):
        super().__init__()
        if expert_pool not in {"flat", "gap", "pool2avg", "pool2max"}:
            raise ValueError(
                "expert_pool must be one of: flat, gap, pool2avg, pool2max"
            )
        self.expert_pool = expert_pool
        
        # 1x1 Bottleneck Compressor (e.g., 64 -> 32 channels)
        self.head_conv = nn.Conv2d(mixer_channels, bottleneck_channels, kernel_size=1)
        self.head_act = nn.ReLU(inplace=True)

        if expert_pool == "flat":
            hidden_in = bottleneck_channels * 64
        elif expert_pool == "gap":
            hidden_in = bottleneck_channels
        else:
            hidden_in = bottleneck_channels * 16

        # Fast Dense Layer after chosen pooling path.
        self.head_hidden = nn.Linear(hidden_in, hidden_dim)
        self.head_act2 = nn.ReLU(inplace=True)
        
        # Outputs
        self.head_wdl = nn.Linear(hidden_dim, 3)
    
    def forward(self, x):
        # Compress & ReLU
        x = self.head_act(self.head_conv(x))

        if self.expert_pool == "flat":
            x = torch.flatten(x, start_dim=1)
        elif self.expert_pool == "gap":
            x = x.mean(dim=(2, 3))
        elif self.expert_pool == "pool2avg":
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
            x = torch.flatten(x, start_dim=1)
        else:
            x = F.max_pool2d(x, kernel_size=2, stride=2)
            x = torch.flatten(x, start_dim=1)

        # Dense Math
        x = self.head_act2(self.head_hidden(x))

        # Per-expert softmax WDL.
        wdl = F.softmax(self.head_wdl(x), dim=1)
        return wdl


def apply_top2_routing(base_weights: torch.Tensor, dominant_cutoff: float = 0.8):
    """
    Exact PyTorch equivalent of C++ MoERouting::route_top2_base_experts +
    MoERouting::collapse_top2_if_dominant.

    Selects the top-2 base experts, renormalizes their weights to sum to 1, and
    linearly tapers top-1 weight on [0.5, dominant_cutoff] -> [0.5, 1.0] so
    top1 >= dominant_cutoff collapses smoothly to weight (1.0, 0.0).
    """
    top_vals, top_idx = torch.topk(base_weights, k=2, dim=1)
    denom = top_vals.sum(dim=1, keepdim=True)
    valid = denom > 1e-20
    safe_denom = torch.where(valid, denom, torch.ones_like(denom))
    w0 = torch.where(
        valid,
        top_vals[:, 0:1] / safe_denom,
        torch.full_like(denom, 0.5),
    )

    if dominant_cutoff <= 0.5:
        w0 = torch.ones_like(w0)
    elif dominant_cutoff < 1.0:
        scale = 0.5 / (dominant_cutoff - 0.5)
        w0 = torch.where(
            w0 >= dominant_cutoff,
            torch.ones_like(w0),
            torch.clamp(0.5 + (w0 - 0.5) * scale, 0.5, 1.0),
        )

    w1 = 1.0 - w0
    top_prob = torch.cat([w0, w1], dim=1)
    sparse = torch.zeros_like(base_weights)
    sparse.scatter_(1, top_idx, top_prob)
    return sparse, top_idx


def compute_factorized_base_weights(planes_list, global_v: torch.Tensor) -> torch.Tensor:
    """
    Exact PyTorch/ONNX equivalent of C++ ExpertRouter::compute_weights(FactorizedInput)
    for the 4 base experts [TACTICAL, STRATEGIC, MAJOR_END, MINOR_END].
    """
    dtype = global_v.dtype

    phase = global_v[:, 14]

    major_mat = (
        (global_v[:, 6] + global_v[:, 7]) * (2.0 * 5.0)
        + (global_v[:, 8] + global_v[:, 9]) * (1.0 * 9.0)
    )
    minor_mat = (
        (global_v[:, 2] + global_v[:, 3]) * (2.0 * 3.0)
        + (global_v[:, 4] + global_v[:, 5]) * (2.0 * 3.0)
    )
    total_mat = major_mat + minor_mat
    major_ratio = torch.where(
        total_mat < 1e-6,
        torch.full_like(total_mat, 0.5),
        major_mat / torch.clamp(total_mat, min=1e-6),
    )

    # Plane 0 = PRESENCE, Plane 2 = ATTACKS across groups 0..5 (US) and 6..11 (THEM).
    us_attacks = torch.stack(
        [(planes_list[g][:, 2] > 0.5).to(dtype) for g in range(6)], dim=1
    ).amax(dim=1)
    them_attacks = torch.stack(
        [(planes_list[g][:, 2] > 0.5).to(dtype) for g in range(6, 12)], dim=1
    ).amax(dim=1)

    def has_overlap(attacks_union: torch.Tensor, target_group: int) -> torch.Tensor:
        target_presence = (planes_list[target_group][:, 0] > 0.5).to(dtype)
        return (attacks_union * target_presence).amax(dim=(1, 2))

    us_in_check = has_overlap(them_attacks, 5)
    them_in_check = has_overlap(us_attacks, 11)

    them_rook_thr = has_overlap(us_attacks, 9)
    them_queen_thr = has_overlap(us_attacks, 10)
    us_rook_thr = has_overlap(them_attacks, 3)
    us_queen_thr = has_overlap(them_attacks, 4)

    cct = (
        us_in_check * 10.0
        + them_in_check * 10.0
        + has_overlap(us_attacks, 6) * 1.0
        + has_overlap(us_attacks, 7) * 3.0
        + has_overlap(us_attacks, 8) * 3.0
        + them_rook_thr * 5.0
        + them_queen_thr * 9.0
        + has_overlap(them_attacks, 0) * 1.0
        + has_overlap(them_attacks, 1) * 3.0
        + has_overlap(them_attacks, 2) * 3.0
        + us_rook_thr * 5.0
        + us_queen_thr * 9.0
        + torch.maximum(us_rook_thr, us_queen_thr) * 3.0
        + torch.maximum(them_rook_thr, them_queen_thr) * 3.0
    )

    endgame_factor = torch.sigmoid((phase - 0.65) * 8.0)
    middlegame_factor = 1.0 - endgame_factor
    tactical_strength = torch.sigmoid((cct - 6.0) / (14.0 - 6.0) * 4.0 - 2.0)

    raw_base = torch.stack(
        [
            torch.clamp(middlegame_factor * tactical_strength * 5.0, min=0.5),
            torch.clamp(middlegame_factor * (1.0 - tactical_strength) * 5.0, min=0.5),
            torch.clamp(endgame_factor * major_ratio * 5.0, min=0.5),
            torch.clamp(endgame_factor * (1.0 - major_ratio) * 5.0, min=0.5),
        ],
        dim=1,
    )
    return F.softmax(raw_base, dim=1)


def compute_factorized_top2_weights(
    planes_list, global_v: torch.Tensor, dominant_cutoff: float = 0.8
):
    base_weights = compute_factorized_base_weights(planes_list, global_v)
    return apply_top2_routing(base_weights, dominant_cutoff=dominant_cutoff)


class ChessNetFactorizedMoE(nn.Module):
    # Channel counts per branch (Rich setup):
    # Pawns/Kings/Knights=4, Sliders=5 (x-ray).
    # Order: WP, WN, WB, WR, WQ, WK, BP, BN, BB, BR, BQ, BK
    PLANES_PER_TYPE = [4, 4, 5, 5, 5, 4, 4, 4, 5, 5, 5, 4]

    def __init__(self, 
                 n_globals=21, 
                 branch_dim=16, 
                 mixer_out=64, 
                 n_bypass=12, 
                 n_experts=4,
                 expert_bottleneck=32,
                 expert_hidden=128,
                 expert_pool="flat"):
        super().__init__()
        if expert_pool not in {"flat", "gap", "pool2avg", "pool2max"}:
            raise ValueError(
                "expert_pool must be one of: flat, gap, pool2avg, pool2max"
            )
        self.expert_pool = expert_pool
        self.n_experts = n_experts
        
        # 1. The 12 Independent Piece Branches
        self.branches = nn.ModuleList([
            PieceBranch(in_channels=in_ch, mid_channels=branch_dim) 
            for in_ch in self.PLANES_PER_TYPE
        ])
        
        # 2. The Pointwise Mixer (Delta-Accumulator target)
        mixer_in_channels = (12 * branch_dim) + n_bypass
        self.pointwise_mixer = nn.Conv2d(mixer_in_channels, mixer_out, kernel_size=1)
        
        # 3. Global Scalar Injection
        self.stem_global = nn.Linear(n_globals, mixer_out)
        
        self.mixer_act = nn.ReLU(inplace=True)
        
        # 4. The Experts
        self.experts = nn.ModuleList([
            LightExpert(
                mixer_channels=mixer_out, 
                bottleneck_channels=expert_bottleneck, 
                hidden_dim=expert_hidden,
                expert_pool=expert_pool,
            ) for _ in range(n_experts)
        ])

    def forward(self, *inputs, weights=None):
        if len(inputs) == 3 and isinstance(inputs[0], (list, tuple)):
            planes_list, bypass, global_v = inputs
        elif len(inputs) == 14:
            planes_list = list(inputs[:12])
            bypass = inputs[12]
            global_v = inputs[13]
        else:
            raise ValueError(
                "Expected either (planes_list, bypass, global_v) or 14 tensor inputs "
                "(12 piece planes, bypass, global_v)."
            )

        # 1. Evaluate Branches (In C++, 90% of these are skipped and fetched from cache)
        branch_outs = []
        for i, branch in enumerate(self.branches):
            branch_outs.append(branch(planes_list[i]))
            
        # 2. Concatenate Branches + Bypass Lanes
        x = torch.cat(branch_outs + [bypass], dim=1)
        
        # 3. Pointwise Mixer
        x = self.pointwise_mixer(x)
        
        # 4. Inject Globals and apply ReLU
        g = self.stem_global(global_v).view(-1, x.shape[1], 1, 1)
        x = self.mixer_act(x + g)

        # 5) Evaluate all experts.
        expert_wdl = []
        for expert in self.experts:
            w = expert(x)
            expert_wdl.append(w)
        expert_wdl = torch.stack(expert_wdl, dim=1)  # [B, E, 3]

        # 6) Mixture routing: use caller-provided weights if given, otherwise
        # compute exact C++ ExpertRouter + MoERouting top-2 sparse weights.
        w = weights
        if w is None:
            if self.n_experts == 4 and self.stem_global.in_features >= 15:
                w, _ = compute_factorized_top2_weights(planes_list, global_v)
                w = w.to(dtype=expert_wdl.dtype)
            else:
                w = torch.full(
                    (expert_wdl.size(0), self.n_experts),
                    1.0 / float(self.n_experts),
                    dtype=expert_wdl.dtype,
                    device=expert_wdl.device,
                )
        if w.dim() == 1:
            w = w.unsqueeze(0)
        if w.size(1) != self.n_experts:
            raise ValueError(
                f"weights must have shape [B, {self.n_experts}] or [{self.n_experts}]"
            )
        wdl_out = (expert_wdl * w.unsqueeze(-1)).sum(dim=1)
            
        return wdl_out
    



if __name__ == "__main__":
    # Quick test to verify dimensions and forward pass
    model = ChessNetFactorizedMoE(expert_bottleneck=16, mixer_out=512)
    model.eval()
    
    # Dummy input data
    planes_list = [torch.randn(1, in_ch, 8, 8) for in_ch in ChessNetFactorizedMoE.PLANES_PER_TYPE]
    bypass = torch.randn(1, 12, 8, 8)
    global_v = torch.randn(1, 21)


    # print number of parameters    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {sum(p.numel() for p in model.parameters())}")
    wdl = model(planes_list, bypass, global_v)
    print("WDL Output Shape:", wdl.shape)  # Expected: (1, 3)

    # printing number of parameters in each part
    print("\nParameter Counts:")
    total_params = sum(p.numel() for p in model.parameters())
    branches_params = sum(p.numel() for n, p in model.named_parameters() if "branches" in n)
    stem_global_params = sum(p.numel() for n, p in model.named_parameters() if "stem_global" in n)
    pointwise_mixer_params = sum(p.numel() for n, p in model.named_parameters() if "pointwise_mixer" in n)
    backbone_params = sum(p.numel() for n, p in model.named_parameters() if "branches" in n or "pointwise_mixer" in n or "stem_global" in n)
    expert_params = sum(p.numel() for n, p in model.named_parameters() if "experts" in n)
    print(f"  Total: {total_params}")
    print(f"  Branches: {branches_params} ({branches_params/total_params:.2%})")
    print(f"  Stem Global: {stem_global_params} ({stem_global_params/total_params:.2%})")
    print(f"  Pointwise Mixer: {pointwise_mixer_params} ({pointwise_mixer_params/total_params:.2%})")
    print(f"  Backbone (Branches + Mixer + Stem): {backbone_params} ({backbone_params/total_params:.2%})")
    print(f"  Experts: {expert_params} ({expert_params/total_params:.2%})")
